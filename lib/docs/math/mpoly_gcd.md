[A](../../../README.md) › [Math](../../../README.md#math) › [Multivariate polynomials](mpoly.md)

# Greatest common divisors, resultants and square-free factorisation

The greatest common divisors, the resultants and the square-free factorisations of `MPolynomial<T>` of `a::math::mpoly`, for its four coefficient types: `Number`, `Rational`, `u64` (a prime of one word) and `Residue` (a prime of any size). The methods are bounded by `T: GcdCoefficient`, a sealed trait that all four implement. Every greatest common divisor is proved by division before it is returned, and a resultant over the integers is certain by a bound, whatever the random points and the primes on the way.

| Item | What it is |
| --- | --- |
| `p.gcd(&q)` | The greatest common divisor, by the algorithm the rules below choose |
| `p.gcd_brown(&q)` | By Brown's dense interpolation |
| `p.gcd_zippel(&q)` | By Zippel's sparse interpolation |
| `p.gcd_subresultant(&q)` | By the subresultant sequence of remainders in the main variable |
| `p.gcd_heuristic(&q)` | Over the integers, by the heuristic of the values at a large integer alone: `None` where it fails |
| `p.lcm(&q)` | The least common multiple, `p·q / gcd` |
| `p.gcd_cofactors(&q)` | `(g, p/g, q/g)` |
| `p.content_in(v)`, `p.primitive_part_in(v)` | The greatest common divisor of the coefficients of the powers of the variable `v`, and the polynomial divided by it |
| `p.resultant(&q, v)` | The resultant with respect to `v`: the determinant of Sylvester's matrix, a polynomial without `v` |
| `p.discriminant(v)` | `(-1)^(d(d-1)/2)·res(p, ∂p/∂v) / lc(p)` for the degree `d` in `v` |
| `p.square_free()` | The square-free factorisation, a `SquareFree<T>`: `unit` and `factors`, each with its multiplicity |
| `s.product(&ring)` | The polynomial a `SquareFree` is of |
| `p.is_square_free()`, `p.square_free_part()` | Whether no divisor but constants is there twice; the product of the factors, each once |

## Conventions

- A greatest common divisor over the integers has a positive leading coefficient and holds the greatest common divisor of the two contents; over the rationals and the prime fields it is monic. `gcd(0, 0) = 0`, and `gcd(p, 0)` is `p` normalised so. Which term leads depends on the ring's order, and so does the sign over the integers; nothing else does. `lcm` and `content_in` are normalised in the same way, and `lcm` is 0 when an operand is.
- `res(p, q)` is 0 when either is 0; for an operand without `v` it is that operand to the power of the degree of the other in `v` (1 for two such); and `res(q, p) = (-1)^(deg p·deg q)·res(p, q)`. These are the conventions of `Polynomial::resultant` and `ModPolynomial::resultant`.
- The discriminant is 0 for 0 and for a polynomial without `v`. Over a prime field the derivative counts with the degree `d - 1` also where the prime divides `d`, as in `ModPolynomial::discriminant`; where the derivative is 0 the discriminant is 0.
- A square-free factorisation has one factor a multiplicity, the multiplicities increasing: the product of the irreducible divisors of that multiplicity. Over the integers the factors are primitive with positive leading coefficients and `unit` is the content with the sign of the leading coefficient; over the rationals and the prime fields the factors are monic and `unit` is the leading coefficient. For 0 the unit is 0 and there are no factors. `is_square_free` does not look at the unit: `4x` is square-free over the integers, 0 is not.

## Examples

```rust
use a::math::mpoly::{Order, Ring};
use a::math::numbers::Number;

let r = Ring::<Number>::new(&["x", "y", "z"], Order::Lex);
let g = r.parse("2*x*y - z^2 + 3").unwrap();
let (a, b) = (&g * &r.parse("x^2 + y*z").unwrap(), &g * &r.parse("6*x - 4*z^3").unwrap());

// `gcd` chooses the algorithm; each can be asked for by name, and all agree.
let d = a.gcd(&b);
assert_eq!(d, g);
assert_eq!(d, a.gcd_brown(&b));
assert_eq!(d, a.gcd_zippel(&b));
assert_eq!(d, a.gcd_subresultant(&b));
assert_eq!(a.gcd_heuristic(&b), Some(g.clone()));
let (d, a_over_d, b_over_d) = a.gcd_cofactors(&b);
assert_eq!(&d * &a_over_d, a);
assert_eq!(b_over_d.to_string(), "6*x - 4*z^3");
let lcm = r.parse("x^2 - y^2").unwrap().lcm(&r.parse("x*z + y*z").unwrap());
assert_eq!(lcm.to_string(), "x^2*z - y^2*z");

// The content with respect to x: the greatest common divisor of the coefficients of its powers.
let p = r.parse("(2*y^2 - 2)*x^2 + (4*y + 4)*x + 6*y^2 + 6*y").unwrap();
assert_eq!(p.content_in(0).to_string(), "2*y + 2");
assert_eq!(p.primitive_part_in(0).to_string(), "x^2*y - x^2 + 2*x + 3*y");

// A resultant eliminates a variable: the y of the common points of a circle and a hyperbola.
let (circle, hyperbola) = (r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap());
assert_eq!(circle.resultant(&hyperbola, 0).to_string(), "y^4 - 5*y^2 + 4");
assert_eq!(r.parse("x^2 + y*x + z").unwrap().discriminant(0).to_string(), "y^2 - 4*z");

// The square-free factorisation: one factor a multiplicity.
let f = r.parse("12*(x + y)^3*(x - z)^3*(y*z + 1)*x^2").unwrap();
let s = f.square_free();
assert_eq!(s.unit, Number::from(12));
let factors: Vec<(String, u64)> = s.factors.iter().map(|(q, m)| (q.to_string(), *m)).collect();
let expected = [("y*z + 1", 1), ("x", 2), ("x^2 + x*y - x*z - y*z", 3)];
assert!(factors.iter().map(|(q, m)| (q.as_str(), *m)).eq(expected));
assert_eq!(s.product(&r), f);
assert!(!f.is_square_free());

// In characteristic 3 the derivative of x³ + y in x is 0, and the factor is found all the same.
let f3 = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 3).unwrap();
let s = f3.parse("(x^3 + y)^2*(x + y)^3").unwrap().square_free();
let factors: Vec<(String, u64)> = s.factors.iter().map(|(q, m)| (q.to_string(), *m)).collect();
assert_eq!(factors, [("x^3 + y".to_string(), 2), ("x + y".to_string(), 3)]);
```

## Greatest common divisors

**Reduction.** The content of the coefficients (over the integers) and the monomial that divides each operand are taken out; an operand that is then a term ends it. A variable that only one operand has leaves: the result is the greatest common divisor of the other operand with the coefficients of that variable's powers. The two polynomials that remain have the same variables. They go into a ring of those variables alone in the lexicographic order, the variable of the greatest degree (the lesser of the two operands' degrees) first, as the main variable, and the others by falling degree.

**Over a prime field.** With the main variable `x₀`, the contents with respect to it are taken out (greatest common divisors in fewer variables), and `Γ`, the greatest common divisor of the two leading coefficients in `x₀`, is made. Both interpolations build `H = (Γ / lc g)·g` for the greatest common divisor `g` of the primitive parts: at a point of the other variables where `Γ` does not vanish, the monic greatest common divisor in `x₀` of the two images, times the value of `Γ`, is the image of `H` whenever its degree is that of `g`, and its degree is never less. An image of degree 0 ends the work at once: the primitive parts have no common divisor. The primitive part of `H` in `x₀` is accepted when it divides both operands. That proves it: it is a common divisor whose degree in `x₀` no common divisor passes.

- *Brown's dense interpolation.* The last variable takes values; the images are made by the same rule in the variables before it, down to `x₀` alone, where `ModPolynomial`'s kernels give the greatest common divisor. An image of a higher degree in `x₀` than the others is of an unlucky point and is dropped, one of a lower degree drops those kept so far. The bound of the degree of `H` in the variable (the lesser of the operands' degrees plus that of `Γ`) plus one images are joined by Newton's interpolation; both bounds are lowered first to the degrees of the greatest common divisors in the variable alone at up to four random points of the others, which the degree of `H` cannot pass, and a degree 0 found so for the main variable ends the work with the contents. The points are `m·i + 1` for `i = 0, 1, …` around the field, which are all different.
- *Zippel's sparse interpolation.* The first value of a variable gives, by the same rule in the variables before it, the monomials of the image: the skeleton. For every further value the variables between take the values `β, β², …` of a random point, one more than the widest power of `x₀` in the skeleton has monomials; the greatest common divisors in `x₀` there, times the values of `Γ`, give for each power of `x₀` a transposed Vandermonde system for the coefficients of its monomials, solved in a number of operations quadratic in its size. The equation left over checks each system, as does a power of `x₀` that the skeleton has not. The coefficient of every monomial is interpolated in the variable until one more image changes nothing or the degree bound is reached. An image that does not fit the skeleton, a run of unlucky points, or a result that does not divide the operands starts the algorithm again with other random points, three times in all; then Brown's interpolation answers. With two variables the two are the same.
- *The subresultant sequence* in `x₀`, with coefficients that are polynomials in the other variables, their contents by the same method: it needs no points, and answers where the field has fewer than a degree bound plus one of them usable (GF(2), GF(3), …).

*The rule.* Zippel's interpolation for three variables or more and a field of at least `2²⁰` elements; Brown's otherwise; the subresultant sequence where Brown's has not the points. How many of the monomials the operands have does not enter: Zippel's was the faster of the two in every measurement, the dense ones too (see below).

**Over the integers.**

- *The heuristic* (Char, Geddes, Gonnet). The last variable takes an integer value `ξ = 2·min(‖a‖, ‖b‖) + 2`, with `‖·‖` the greatest absolute value of a coefficient; the greatest common divisor `γ` of the two values is made by the same rule down to integers; the digits of `γ` to the base `ξ`, between `-ξ/2` and `ξ/2`, are the coefficients of a polynomial in that variable, and its primitive part is the result if it divides both operands. Otherwise `ξ` grows by `73794/27011`; after six candidates that failed, over all the variables together, the heuristic gives up. The division is a proof for every such `ξ`: a common divisor `g = h·u` with `h` the candidate has `u(ξ)` an integer that divides the content taken out, at most `ξ/2`; a `u` with another variable would have a leading coefficient that vanishes at `ξ`, and a `u` in the last variable alone would be greater than `ξ/2` there, as the zeros of the divisors of a polynomial with coefficients up to `N` are below `N + 1`.
- *Images modulo primes.* The primes go down from `2⁶²`. With `γ` the greatest common divisor of the two leading coefficients, a prime that divides `γ` is passed over; the image is the monic greatest common divisor modulo the prime (by the rule of the prime fields) times `γ`. An image that leads with a greater monomial than those so far is of an unlucky prime and is dropped; one that leads with a lesser drops what was joined. The images are joined by the Chinese remainder theorem, every coefficient kept between minus a half and a half of the product of the primes; when one more prime changes nothing, the primitive part is tried and is the result if it divides both operands.

*The rule.* With the size of a pair the bits of the lesser `‖·‖` plus two, times the product over the variables of the greater degree plus one (the bits of the integers the heuristic would make): the heuristic where the size is at most `2¹⁵`, and where it is at most `2²²` and the operands are dense, having together at least a quarter of the monomials of their two boxes of degrees (the products of the degrees plus one); the images otherwise, and where the heuristic fails. `gcd_heuristic` answers `None` at once above `2²²`. `gcd_brown` and `gcd_zippel` take the images, each by its interpolation. In one variable it is `Polynomial::gcd`.

**Over the rationals** it is the greatest common divisor of the primitive integer polynomials, made monic. **Over a prime of any size** the algorithms of the prime fields run on `Residue` with `ModPolynomial` in one variable.

## Resultants

Over a prime field (Collins): the variable `v` first; each other variable `u` takes `deg_v(q)·deg_u(p) + deg_v(p)·deg_u(q) + 1` values at which neither leading coefficient in `v` vanishes, so that Sylvester's matrix keeps its size; the resultants of the images are made by the same rule down to `ModPolynomial::resultant`, and Newton's interpolation joins them. The bound is that of the degree of the determinant: it is a sum of products of `deg_v(q)` coefficients of `p` and `deg_v(p)` of `q`. A field with fewer points than that gets the subresultant sequence in `v`, which divides exactly and needs none.

Over the integers the resultants modulo the primes below `2⁶²` that keep both degrees in `v` are joined by the Chinese remainder theorem until the product of the primes is more than twice `‖p‖₁^deg_v(q) · ‖q‖₁^deg_v(p)`, where `‖·‖₁` is the sum of the absolute values of the coefficients. That bounds every coefficient of the determinant: `‖·‖₁` of a product, or of a sum, is at most the product, or the sum, of those of the operands, so `‖·‖₁` of a determinant is at most the product over the rows of the sum of `‖·‖₁` of the row's entries, and each of the `deg_v(q)` rows of `p` sums to `‖p‖₁`. The result is certain, not probable. Over the rationals the denominators are cleared and the powers of them divided out. In one variable it is `Polynomial::resultant`.

## Square-free factorisation

The variables that divide the polynomial are factors by themselves. In characteristic 0 it is Yun's algorithm for the first variable `x` that is left: with `f` primitive in `x`, `g = gcd(f, f')`, `w = f/g` and `y = f'/g`, each step takes `z = y - w'` and `gcd(w, z)` is the factor of the next multiplicity; then the content with respect to `x` is factored by the same rule, and the factors of one multiplicity are multiplied. Over the rationals it is that of the primitive integer polynomial.

In characteristic `p` the derivative of an irreducible divisor may be 0 in a variable (`x^p + y`), and that of a power `p` is. For a variable in which the derivative of `f` is not 0: `gcd(f, f')` has every irreducible divisor `q` of the multiplicity `e` to the power `e - 1` where `q' ≠ 0` and `p` does not divide `e`, and to the power `e` otherwise. The divisors of the first kind are found with their multiplicities by the loop of greatest common divisors, as in characteristic 0; what is left is the product of the second kind and is factored again by the same rule, as is the content. A polynomial whose every derivative is 0 is the power `p` of the polynomial of its exponents divided by `p`, with the same coefficients (a prime field's elements are their own powers `p`), and the multiplicities of that one's factors are multiplied by `p`.

## Limits

- A field too small for the interpolations gets the subresultant sequence, which is much slower: there is no interpolation over an extension of the field.
- Brown's interpolation makes a number of images that is the product of the degree bounds plus one of all the variables but the main one, whatever the number of terms.
- Zippel's interpolation is given a field of fewer than `2²⁰` elements only when asked by name, and there it often fails its three trials before Brown's answers.
- The images of a greatest common divisor over the integers are made from nothing for every prime; the skeleton of one prime is not used for the next.
- The resultant by interpolation makes the product of the bounds plus one of resultants in one variable; the degrees in `v` must fit `u32` over the integers.
- A multiplicity of a square-free factor fits `u64`.
- There is no factorisation into irreducible factors here: it is [issue #61](https://github.com/nettrash/a/issues/61).

## Speed

One pair, the best of three, in milliseconds, on an Apple M4 Max on one thread in a release build, with FLINT 3.6 on the same pair (`fmpz_mpoly_gcd` and `nmod_mpoly_gcd`). `Z` is the integers and `P` the prime `2⁶² - 57`. These are the times of the first version, before the pass that tunes it.

| Pair (terms of the operands; terms of the result) | `Z` | FLINT `Z` | `P` | FLINT `P` |
| --- | ---: | ---: | ---: | ---: |
| 2 variables, small (22, 28; 6) | 0.18 | 0.045 | 0.13 | 0.023 |
| 2 variables, dense (625, 625; 169) | 6.8 | 0.57 | 3.6 | 0.19 |
| 3 variables, dense (1331, 1330; 216) | 9.5 | 1.7 | 4.3 | 0.56 |
| 4 variables, dense (2369, 2367; 192) | 15.4 | 5.4 | 8.1 | 2.0 |
| 5 variables, dense (16805, 16800; 1024) | 222 | 55 | 85 | 19 |
| 3 variables, sparse, degree 20 (201, 211; 17) | 4.6 | 2.2 | 1.5 | 2.3 |
| 5 variables, sparse (182, 168; 14) | 8.7 | 1.2 | 2.9 | 1.1 |
| 6 variables, sparse (629, 899; 30) | 38.8 | 1.7 | 12.9 | 4.3 |
| 4 variables, sparse, high degree (182, 140; 14) | 23.3 | 11.8 | 7.8 | 3.9 |
| 4 variables, no common divisor (18, 23; 1) | 0.027 | 0.008 | 0.018 | 0.009 |

By algorithm on the same pairs over `P`: Brown's 7.3 against Zippel's 4.3 for the dense pair in three variables, 15.6 against 8.1 in four, 7.5 against 1.5 for the sparse pair in three. Over the integers the heuristic takes 5.7, 9.4, 15.2 and 221 on the four dense pairs where the images modulo primes take 13.7, 18.8, 27.8 and 347, and 29.5 on the sparse pair in three variables where the images take 4.6.

FLINT is the faster on every pair over the integers, by 2.0 to 23 times, and on nine of the ten modulo the prime, by 2.0 to 19 times; the sparse pair in three variables of degree 20 takes 0.65 of FLINT's time there.

## Verification

| What | Against | How |
| --- | --- | --- |
| Greatest common divisors, resultants, discriminants, square-free factorisations | FLINT 3.6 (`lib/tests/math/mpoly/data/flint_gcd.txt`, made by `flint_gcd.c` and `flint_gcd.py` beside it) | 84 greatest common divisors, 68 resultants, 67 discriminants and 68 square-free factorisations, over the integers, the rationals (three variables) and the primes `2⁶⁴ - 59`, `2⁶¹ - 1`, 7, 3 and 2, in two to four variables and the lexicographic, graded lexicographic and graded reverse lexicographic orders. Every result is the same. Every third case of a prime is also run on `Residue` |
| The algorithms by name | The same data | The greatest common divisors are asked of `gcd` and, in characteristic 0 or above 100, of `gcd_zippel`, of `gcd_brown` where the product of the lesser degrees plus one is at most 2000, and of `gcd_subresultant` for two variables of degrees up to 8 |
| Square-free factorisations | The same data | FLINT's square-free factors are grouped by multiplicity and normalised before they are compared, and the unit is compared through the product. The cases FLINT does not answer (some resultants, discriminants and factorisations in a small characteristic) are not in the data |
| Constructed greatest common divisors | `gcd(g·a, g·b)` for random sparse `g`, `a`, `b` in one to six variables and dense ones in two and three | All four coefficient types, the primes 2, 3, 5, 101, `2⁶² - 57` and `2⁶⁴ - 59`, and every order. Each result is normalised, divides both operands, is divisible by `g`, leaves cofactors whose greatest common divisor is 1, is the same with the operands exchanged, and is what `gcd_brown`, `gcd_zippel` and (up to three variables) `gcd_subresultant` give; `lcm·gcd` is the product |
| Special cases | – | Zeros, constants, terms, operands in different variables, leading coefficients that are polynomials, contents in a variable, the heuristic against `gcd`, the same result in every order, and primes that divide a leading coefficient or give an image of too high a degree |
| Resultants | The determinant of Sylvester's matrix by fraction-free elimination | The product rule, the exchange of the operands, 0 exactly where the operands have a common divisor with the variable, the conventions for operands without the variable, and the discriminant of a product, `disc(p)·disc(q)·res(p, q)²` |
| Square-free factorisation | Products of known powers | The powers of the characteristic for 2, 3 and 5 in `u64` and `Residue` rings, the product of the result, factors that are square-free and have no common divisor with each other |

The tests are `cargo test --test math -- mpoly::gcd mpoly::resultant mpoly::squarefree`.
