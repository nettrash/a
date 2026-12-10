[A](../../../README.md) › [Math](../../../README.md#math) › [Multivariate polynomials](mpoly.md)

# Gröbner bases by F4

[`groebner_basis`](mpoly_groebner.md) of `a::math::mpoly` computes the reduced Gröbner basis of an ideal by Faugère's F4 over the field of a prime of one word (`Ring<u64>`), and over the rationals (`Ring<Rational>`) by the multi-modular method on top of it: F4 modulo several primes, the results joined and lifted to fractions, and the basis proved before it is returned. Both give the same form: the elements with the leading coefficient 1, no term of an element divisible by the leading monomial of another, the element of the least leading monomial first; nothing for the zero ideal and `[1]` for the whole ring. Every order of a `Ring` works (`Lex`, `GradedLex`, `GradedRevLex`, `Weighted`, `Blocks`), and every prime of one word, from 2 to `2⁶⁴ - 59`.

This page has the two methods, what they were verified against and their times. There is no function of its own here: the methods are reached through `groebner_basis`, and through everything that calls it (the operations on ideals, elimination, [the change of order and `solve`](mpoly_solve.md)). Over a prime of more than one word (`Ring<Residue>`) `groebner_basis` is Buchberger's algorithm.

## Examples

```rust
use a::math::mpoly::{GroebnerBasis, Order, Ring, groebner_basis};
use a::math::rational::Rational;

// Katsura's system in three variables, modulo 65521: F4.
let gens = ["x + 2*y + 2*z - 1", "x^2 + 2*y^2 + 2*z^2 - x", "2*x*y + 2*y*z - y"];
let r = Ring::<u64>::modulo(&["x", "y", "z"], Order::GradedRevLex, 65521).unwrap();
let f: Vec<_> = gens.iter().map(|s| r.parse(s).unwrap()).collect();
let g = groebner_basis(&r, &f);
assert_eq!(g.len(), 4);
assert_eq!(g.polynomials()[0].to_string(), "x + 2*y + 2*z + 65520");
assert_eq!(g, GroebnerBasis::buchberger(&r, &f));

// The same over the rationals: F4 modulo primes, lifted and proved.
let r = Ring::<Rational>::new(&["x", "y", "z"], Order::GradedRevLex);
let f: Vec<_> = gens.iter().map(|s| r.parse(s).unwrap()).collect();
let g = groebner_basis(&r, &f);
let text: Vec<String> = g.polynomials().iter().map(|p| p.to_string()).collect();
assert_eq!(
    text,
    [
        "x + 2*y + 2*z - 1",
        "y*z + 6/5*z^2 - 1/10*y - 2/5*z",
        "y^2 - 3/5*z^2 - 1/5*y + 1/5*z",
        "z^3 - 79/210*z^2 + 1/30*y + 1/70*z",
    ]
);
assert!(GroebnerBasis::is_groebner_basis(g.polynomials()));

// An order that compares no degree first goes through homogeneous generators.
let lex_ring = r.with_order(Order::Lex);
let in_lex: Vec<_> = f.iter().map(|p| p.in_ring(&lex_ring)).collect();
let lex = groebner_basis(&lex_ring, &in_lex);
assert_eq!(lex.polynomials()[0].to_string(), "z^4 - 10/21*z^3 + 1/84*z^2 + 1/84*z");
```

## F4 over a prime of one word

The algorithm is that of Faugère's paper ("A new efficient algorithm for computing Gröbner bases (F4)", 1999), with the linear algebra split as Faugère and Lachartre split it (2010).

- **Monomials.** Every monomial of a computation is held once, in a table found by hashing, and is a number from then on. A monomial is stored as the fields of the order's key (sums of exponents with weights, compared field by field), so a product is a sum of fields and a comparison reads the fields in turn. Each monomial has a word of bits that tells most non-divisors apart without reading the exponents. Polynomials are turned into this form at the entry and back at the exit, and nowhere between.
- **Critical pairs.** Gebauer and Möller's update, as the procedure `Update` of Becker and Weispfenning's book: criterion B drops old pairs when an element arrives, criteria M and F thin the new element's pairs, and pairs of coprime leading monomials are never kept. An element whose leading monomial a later one divides makes no new pairs and reduces nothing.
- **Selection.** All pairs of the least degree are reduced together. The degree is that of the least common multiple where the order compares a degree first (`GradedLex`, `GradedRevLex`, `Weighted`, one block), and the sugar otherwise.
- **Symbolic preprocessing.** The rows are the two halves of each selected pair, each once. For every monomial of a row that a leading monomial of the basis divides, the multiple of the first such element (the oldest that is not redundant) joins as a pivot row, and its monomials are looked at in turn. Faugère's `Simplify`, which replaces a multiple by a row already reduced in an earlier matrix, is not implemented.
- **The matrix.** The columns are the monomials, the greatest first. A pivot row is sparse (columns and coefficients, the leading one 1) and is never changed. Each of the other rows is reduced by the pivot rows in a dense row of sums: for a column with a pivot, the multiple of the pivot row is added. The sums are reduced lazily: a sum stays below `p²`, one comparison and one subtraction of `p²` after each product, which is right for every prime its width holds. The width is one word for `p < 2³²` and two words otherwise, so no prime of one word is left out, those above `2⁶³` included.
- **The dense block.** After that reduction a row has entries only in the columns without a pivot. These entries form a dense matrix, much smaller than the whole, whose reduced row echelon form is `ModMatrix::rref` (the PLE decomposition with Strassen–Winograd's products). Its nonzero rows are the new elements: their leading monomials are new, and they are already reduced by each other.
- **The end.** When no pair is left, the elements whose leading monomial no other's divides are kept and the terms after the leading one are replaced by their normal form, with the same matrix code.

Orders that do not compare a degree first (`Lex`, `Blocks` of several blocks) need one more step. F4 reduces every row of a matrix to the end, and for such an order the rows have no bound on their degrees: on cyclic-5 with `Lex` the matrices passed 100,000 columns and the computation did not end in 100 s. Generators that are not homogeneous are therefore made homogeneous by one more variable, the least; the basis is found for the order that compares the degree first and then the monomials by the ring's order, where every matrix is of one degree; then the variable is put to 1 and the result reduced. Cyclic-5 with `Lex` takes 1 ms that way.

## Over the rationals

The method follows Arnold ("Modular algorithms for computing Gröbner bases", 2003) and Idrees, Pfister and Steidel (2011).

1. The denominators of the generators are cleared and their contents removed.
2. The primes are those below `2⁶²` from the top down. A prime that divides the leading coefficient of a generator is passed over.
3. For each prime the reduced basis of the generators modulo it is found by F4.
4. **Unlucky primes.** Bases are gathered only while their sets of leading monomials agree. When a prime gives another set, Arnold's rule says which side is unlucky. First the Hilbert functions: the ideal modulo an unlucky prime is too small in some degree, so the side whose quotient has the greater Hilbert function at the first degree of difference is unlucky (the numerators of the Hilbert series are computed by `H(S/J) = H(S/(J + x)) + t·H(S/(J : x))`). With equal Hilbert functions the leading monomials of a lucky prime are the greater ones: at the least degree where the two sets differ, the set that has the greatest monomial the other lacks is the lucky one. The unlucky side is dropped; if that is the gathered side, the gathering starts again from the new prime. As a guard, a set that three more primes have given than the gathered set replaces it whatever the rule says, and from then on the counts decide alone.
5. **Lifting.** The coefficients are joined by the Chinese remainder theorem one prime at a time (`x ← x + M·((r - x)·M⁻¹ mod p)`), a term that a basis lacks counting as 0 there, and lifted to fractions by `Rational::reconstruct` after every prime, the coefficient that failed last being tried first.
6. **Stability, then proof.** A candidate that the basis of one more prime agrees with is checked exactly, with the ring's own rational arithmetic and its [division](mpoly_arith.md): every generator must reduce to zero by it, and the S-polynomial of every pair that Gebauer and Möller's criteria leave must reduce to zero. A candidate that fails is not checked twice; the primes go on.

The check proves the result only for homogeneous generators (it is Arnold's theorem for homogeneous ideals). For generators that are not homogeneous a candidate can be a Gröbner basis by which every generator reduces to zero and still be the basis of a larger ideal: `{N·x - 1 + y², y²}` has the basis `{1}` modulo every prime that divides `N`, and `{1}` passes both checks. Such generators are therefore made homogeneous by one more variable first, as above; the basis is found and proved for them; then the variable is put to 1, the elements whose leading monomial another's divides are dropped and the rest reduced with exact arithmetic. With `N` the product of the three primes that are taken first, the right basis `{x - 1/N, y²}` is returned (a test).

## Limits

- The exact check of the rational method divides the generators and the S-polynomials by the candidate in rational arithmetic, one at a time; msolve returns its rational basis without a check. The check as one matrix modulo a few more primes with a bound was not built.
- Faugère's `Simplify` is not implemented, and the rows reduced in one matrix are not used as reducers in the next.
- The reduction of a row by the pivot rows is 90 % of the time of Katsura-10 modulo 65521. It keeps one comparison after each product for every prime; sums without it for primes below `2³¹`, columns and coefficients packed together, and the reduction of the pivot rows among themselves in blocks, as Faugère and Lachartre do, were not built.
- The basis is lifted to fractions after every prime, and the primes are taken one after another on one thread.
- An exponent or a degree that passes 64 bits panics, as in the rest of the module.
- A table holds at most `2³² - 2` monomials; the dense block of a matrix is held whole in memory.
- The numerators of the Hilbert series are computed with coefficients of two words and a bound on the work; when either is passed, the rule of the leading monomials alone decides. Neither rule can make a result wrong, since every result is proved; they only decide which primes are thrown away.
- There is no F4 over a prime of more than one word.

## Speed

One thread, Apple M4 Max, release build; seconds. msolve's time is that of its whole process (`msolve -t 1 -g 2`, about 6 ms at the least), Singular's that of `std`. Graded reverse lexicographic order. These are the times of the first version, before the pass that tunes it.

Over prime fields. F4 is this library's; the last two columns are F4 modulo `4611686018427387847` and modulo `18446744073709551557`, which neither tool computes.

| System | Elements | F4, 65521 | msolve | Singular | F4, 2147483647 | msolve | Singular | F4, 62 bits | F4, 64 bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Katsura-8 | 143 | 0.047 | 0.039 | 0.392 | 0.048 | 0.042 | 0.390 | 0.066 | 0.068 |
| Katsura-9 | 272 | 0.303 | 0.184 | 3.87 | 0.314 | 0.194 | 3.82 | 0.450 | 0.460 |
| Katsura-10 | 537 | 2.18 | 1.18 | 32.0 | 2.25 | 1.23 | 31.6 | 3.33 | 3.39 |
| Katsura-11 | 1050 | 17.3 | 9.76 | > 120 | 17.2 | 8.30 | > 120 | 26.7 | 27.0 |
| Cyclic-7 | 209 | 0.091 | 0.074 | 0.502 | 0.095 | 0.074 | 0.482 | 0.124 | 0.128 |
| Cyclic-8 | 372 | 1.74 | 0.872 | 21.8 | 1.77 | 0.867 | 17.3 | 2.57 | 2.60 |
| Eco-9 | 106 | 0.016 | 0.021 | 0.117 | 0.015 | 0.021 | 0.115 | 0.020 | 0.021 |
| Eco-10 | 203 | 0.088 | 0.067 | 1.52 | 0.082 | 0.068 | 1.49 | 0.113 | 0.118 |
| Eco-11 | 389 | 0.545 | 0.346 | 18.8 | 0.514 | 0.339 | 18.3 | 0.735 | 0.754 |
| Eco-12 | 743 | 3.75 | 2.14 | > 120 | 3.57 | 2.19 | > 120 | 5.42 | 5.47 |
| Noon-7 | 495 | 0.127 | 0.111 | 0.201 | 0.159 | 0.112 | 0.201 | 0.228 | 0.236 |
| Noon-8 | 1338 | 1.28 | 0.738 | 2.01 | 1.96 | 0.740 | 2.00 | 3.52 | 3.58 |

The sizes of the reference file (Katsura up to 7, cyclic up to 6, eco up to 7, noon up to 6) take F4 at most 16 ms each modulo 65521; msolve's process takes 6 ms to 21 ms on them and Singular's `std` up to 43 ms.

With the lexicographic order modulo 65521 (through the homogeneous generators), against Singular's `std` with `lp`:

| System | Elements | F4 | Singular |
| --- | ---: | ---: | ---: |
| Katsura-5 | 6 | 0.014 | 0.008 |
| Cyclic-6 | 17 | 0.039 | 0.035 |
| Eco-7 | 7 | 0.018 | 0.017 |
| Noon-5 | 15 | 0.205 | 0.193 |

F4 modulo a prime is within a factor of 2.7 of msolve on every row of the first table, faster on Eco-9, and faster than Singular on all of them. The times of this library were taken while one or two other single-threaded jobs ran on the same machine.

Over the rationals, by `groebner_basis`. The primes are those the result took.

| System | Elements | Multi-modular F4 | Primes | msolve | Singular |
| --- | ---: | ---: | ---: | ---: | ---: |
| Katsura-5 | 22 | 0.0096 | 3 | 0.009 | 0.004 |
| Katsura-6 | 41 | 0.140 | 5 | 0.016 | 0.029 |
| Katsura-7 | 74 | 1.84 | 7 | 0.039 | 0.285 |
| Katsura-8 | 143 | 23.2 | 10 | 0.170 | 2.61 |
| Cyclic-6 | 45 | 0.058 | 3 | 0.013 | 0.023 |
| Cyclic-7 | 209 | 53.6 | 11 | 0.340 | > 120 |
| Eco-7 | 32 | 0.012 | 2 | 0.010 | 0.002 |
| Eco-8 | 59 | 0.109 | 3 | 0.022 | 0.027 |
| Eco-9 | 106 | 0.74 | 3 | 0.056 | 0.425 |
| Eco-10 | 203 | 7.74 | 4 | 0.228 | 9.74 |
| Noon-5 | 72 | 0.014 | 2 | 0.015 | 0.002 |
| Noon-6 | 187 | 0.137 | 2 | 0.056 | 0.028 |
| Noon-7 | 495 | 1.70 | 3 | 0.300 | 0.347 |

The times of this library in this table are the best of three runs, and one run for Katsura-8, Cyclic-7, Eco-9, Eco-10 and Noon-7, on a machine that was running other jobs. The method over the rationals is level with msolve on Katsura-5, Eco-7 and Noon-5, where msolve's time is mostly the start of its process, and slower on the others, by 2.4 to 160 times; it is slower than Singular on all but Cyclic-7 and Eco-10. msolve returns its rational basis without the exact check that this method ends with.

## Verification

Reference bases are in `lib/tests/math/mpoly/data/f4_reference.txt`, made by `f4_reference.py` with Singular 4.4.1 (`std` with `option(redSB)`) and msolve 0.11.0 (`-g 2`): 79 cases of Katsura-3..7, cyclic-4..6, eco-5..7 and noon-4..6.

| Cases | Field | Orders | Compared with |
| --- | --- | --- | --- |
| 28 | GF(65521), GF(2147483647) | `GradedRevLex` | Singular and msolve, which agree on all 28 |
| 30 | GF(65521) | `Lex`, `GradedLex`, `Weighted`, two shapes of `Blocks` | Singular (`lp`, `Dp`, `(a(w),dp)`, `(dp(a),dp(b))`) |
| 14 | the rationals | `GradedRevLex` | Singular and msolve, which agree on all 14 |
| 7 | the rationals | `Lex`, `GradedLex`, `Weighted`, `Blocks` | Singular |

For each case the test compares the number of elements, the set of leading monomials and two sums over the whole basis, `Σ g(a)` and `Σ g(a)·g(b)` at two fixed points modulo a prime (the field's prime; for the rationals `2⁶¹ - 1`); 27 of the cases are small enough to be in the file in full and are compared term by term as well. All 79 pass: 69 of them in the tests that always run, all of them in the test for a release build.

Singular has no prime above `2³¹`. For the 21 rational cases the file also holds the two sums of the rational basis reduced modulo `4611686018427387847` (62 bits) and modulo `18446744073709551557` (64 bits): the bases that F4 finds modulo these two primes have the reference's leading monomials and its sums, in all 42 runs (30 of them in the tests that always run). This is a comparison of the bases modulo large primes with Singular's rational bases, not with a second implementation over those fields.

Independently of any reference, written in the tests with the public `div_rem` alone:

- The defining property (every generator and every S-polynomial reduces to zero; the basis is monic, reduced and sorted) for every random system below, and for the reference cases with small bases: 38 cases in the tests that always run (up to 14 elements over a prime field, 8 over the rationals) and 67 in the release test (up to 50 and 30).
- F4 against a plain Buchberger's algorithm on 960 random systems of 1 to 3 generators in 1 to 3 variables, over 10 primes (2, 3, 5, 65521, the primes next to `2³²` on both sides, a prime of 62 bits, the primes next to `2⁶³` on both sides, `2⁶⁴ - 59`) and every kind of order (4, 5 and 7 orders for 1, 2 and 3 variables). All 960 have the defining property; the plain algorithm, which gives up on a basis of more than 24 elements, finishes on 951 of them and agrees on all 951.
- Dense quadrics with coefficients next to the prime, for 7 primes around the points where the lazy sums change (`2³²`, `2⁶³`, `2⁶⁴`).
- The rational method against the same plain algorithm on 80 random systems with fractions, on 4 systems in 4 variables (two homogeneous, two not; curves and surfaces) under 8 orders each, on a linear system with coefficients of up to 39 digits (49 primes; numerators of 439 digits) and a system of degree 2 made of its products, and on the unlucky and the adversarial inputs described above, with the primes forced to small ones (3, 5, 7, 11).

The tests are `cargo test --test math -- mpoly::f4`, and with `--release` and `-- --ignored` the larger families.
