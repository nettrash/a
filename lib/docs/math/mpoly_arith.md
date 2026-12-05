[A](../../../README.md) › [Math](../../../README.md#math) › [Multivariate polynomials](mpoly.md)

# Arithmetic of polynomials in several variables

The products, the division, the values and the maps of `MPolynomial<T>` of `a::math::mpoly`, for the four coefficient types: `Number`, `Rational`, `u64` (a prime of one word) and `Residue` (a prime of any size). The sums and the differences are merges of the two lists of terms.

| Item | What it is |
| --- | --- |
| `&p * &q` | The product: by packing for dense operands, by the heap otherwise |
| `p.mul_sparse(&q)` | The product by the heap of Monagan and Pearce, whatever the operands |
| `p.mul_dense(&q)` | The product by Kronecker's substitution, whatever the operands |
| `p.mul_term(&c, &e)` | The product by the term `c·x^e`; nothing is sorted |
| `p.sub_mul_term(&c, &e, &q)` | `p − c·x^e·q` by one merge: the step of a reduction |
| `p.scale(&c)`, `p.pow(e)` | The product by a coefficient; the power by squaring |
| `p.div_rem(&[&d1, &d2, …])` | The quotients and the remainder of the division by the divisors in the ring's order |
| `p.div_exact(&d)` | The quotient where `d` divides `p`, `None` otherwise |
| `p.is_divisible_by(&d)` | Whether `d` divides `p` |
| `p.eval(&[x1, x2, …])` | The value at a point, a coefficient |
| `p.eval_var(v, &x)` | The variable `v` replaced by a value; the ring is kept |
| `p.substitute(&[f1, f2, …])` | A polynomial for every variable: the composition, in the ring of the images |
| `p.derivative(v)` | The partial derivative |
| `p.coefficients_in(v)` | The powers of `v` that occur and their coefficients, polynomials without `v`, the highest power first |
| `ring.from_coefficients_in(v, &parts)` | `Σ cₖ·xᵥ^k`, the inverse of the above |
| `p.content()`, `p.primitive_part()` | The content of the coefficients and the polynomial divided by it |
| `p.to_monic()` | The polynomial divided by its leading coefficient, `None` for 0 and where the integers do not divide |
| `p.degrees()`, `p.is_homogeneous()` | The degree in each variable; whether all the terms have one total degree |
| `p.leading_term()`, `p.tail()` | The leading term as a polynomial, and the rest |
| `p.to_univariate(v)` | [`Polynomial<Number>`, `Polynomial<Rational>` or `ModPolynomial`](poly.md) where only `v` occurs, `None` otherwise |
| `ring.from_univariate(&u, v)` | The polynomial in one variable as one of the ring, in the variable `v` |
| `ring.coefficient(&n)` | The coefficient that is the image of an integer: the values `eval` takes over a prime field |
| `p.to_rational(&ring)` | Integers to rationals |
| `p.reduce_into(&ring)` | Integers to any coefficients: reduced modulo the prime of a ring of residues |
| `p.lift(&ring)`, `p.lift_symmetric(&ring)` | Residues to integers: in `0..p`, or in `−p/2..=p/2` |
| `p.clear_denominators(&ring)` | Rationals to integers: `(d·p, d)` for the least positive `d` |
| `p.to_primitive_integer(&ring)` | Rationals to integers: `(q, c)` with `p = c·q`, `q` primitive and `c` the positive content |

The maps between coefficient types take the ring of the result, which has the same variables. Where it has the same order too, the keys of the terms are copied and nothing is sorted.

## Examples

```rust
use a::math::mpoly::{Order, Ring};
use a::math::numbers::Number;
use a::math::rational::Rational;

let r = Ring::<Number>::new(&["x", "y", "z"], Order::GradedRevLex);
let n = |v: i32| Number::from(v);
let (p, q) = (r.parse("x^2*y - 3*z + 1").unwrap(), r.parse("x - y*z").unwrap());

// `*` chooses the method; each can be asked for by name.
let product = &p * &q;
assert_eq!(product, p.mul_sparse(&q));
assert_eq!(product, p.mul_dense(&q));
assert_eq!(q.pow(2).to_string(), "y^2*z^2 - 2*x*y*z + x^2");

// Division by several divisors: f = q₁·p + q₂·q + rest, and no term of the rest is
// divisible by a leading term of a divisor.
let f = r.parse("x^3*y + x*z^2 - 2").unwrap();
let (quotients, rest) = f.div_rem(&[&p, &q]);
assert_eq!(quotients[0].to_string(), "x");
assert!(quotients[1].is_zero());
assert_eq!(rest.to_string(), "x*z^2 + 3*x*z - x - 2");
assert_eq!(&(&quotients[0] * &p) + &rest, f);
assert_eq!(product.div_exact(&q), Some(p.clone()));
assert!(!f.is_divisible_by(&q));

// Values, substitutions and derivatives.
assert_eq!(p.eval(&[n(2), n(3), n(1)]), n(10));
assert_eq!(p.eval_var(2, &n(1)).to_string(), "x^2*y - 2");
let images = [r.parse("y + 1").unwrap(), r.var(1), r.var(0)];
assert_eq!(p.substitute(&images).to_string(), "y^3 + 2*y^2 - 3*x + y + 1");
assert_eq!(p.derivative(0).to_string(), "2*x*y");

// A polynomial in x whose coefficients are polynomials in the other variables, and back.
let parts = p.coefficients_in(0);
assert_eq!((parts[0].0, parts[0].1.to_string()), (2, "y".to_string()));
assert_eq!((parts[1].0, parts[1].1.to_string()), (0, "-3*z + 1".to_string()));
assert_eq!(r.from_coefficients_in(0, &parts), p);

// Between the coefficient types: the ring of the result is given.
let rationals = Ring::<Rational>::new(&["x", "y", "z"], Order::GradedRevLex);
let h = rationals.parse("2/3*x^2 - 4/9*y").unwrap();
let (cleared, d) = h.clear_denominators(&r);
assert_eq!((cleared.to_string(), d), ("6*x^2 - 4*y".to_string(), n(9)));
let f7 = Ring::<u64>::modulo(&["x", "y", "z"], Order::GradedRevLex, 7).unwrap();
let image = r.parse("9*x^2 - 8*y + 14*z").unwrap().reduce_into(&f7);
assert_eq!(image.to_string(), "2*x^2 + 6*y");
assert_eq!(image.lift_symmetric(&r).to_string(), "2*x^2 - y");

// A polynomial in one variable is one of `a::math::poly`.
let u = r.parse("3*y^2 - y + 5").unwrap().to_univariate(1).unwrap();
assert_eq!(u.to_string(), "3*x^2 - x + 5");
```

## Methods

**Keys.** A monomial is a key of packed fields, compared as words under the ring's mask; the key of a product is the sum of the keys (see [the representation](mpoly.md#representation)). Whether a monomial divides another is decided on the keys: the subtraction of each word borrows out of no field, which one expression in the two words and their difference tells, with no spare bit in a field. The sum of two keys is checked for a carry out of a field in the same way.

**The heap product.** With `n ≤ m` terms in the operands, a binary heap holds one row a term of the smaller operand: the next product of that term by a term of the other. The greatest key is taken out with every row that has it, their coefficients are summed, and each row goes back with its next product; the row `i + 1` enters when the row `i` gives up its first product. A row that meets a row of its own key on its way up the heap is chained to it and takes no place. The terms of the product come out sorted, the working memory is `n` keys, and the comparisons are about `n·m·log₂ n`. Keys of one word are compared as words. The sum of the products of one monomial is reduced once: three words hold it for a prime of one word, an integer that is not reduced for a prime of any size. The method is that of Monagan and Pearce.

**The dense product.** `*` packs when both operands have at least 16 terms, the box of the product (the monomials of at most the sum of the degrees in each variable) has at most `2²⁶` monomials, and the pairs of terms are at least as many as the monomials of the box. The exponents `e` go to the power `Σ eᵥ·Π_{u>v}(dᵤ + 1)` of one variable, `Polynomial<Number>`, `Polynomial<Rational>` or `ModPolynomial` multiplies, and the powers go back to monomials, which are sorted by the ring's order.

**Division.** One heap serves all the divisors: a row is a term of a quotient, the products of that term by the terms of its divisor after the leading one. The greater of the next term of the dividend and the top of the heap is the next term of `f − Σ qᵢdᵢ`; the first divisor whose leading term divides it takes it as a term of its quotient, which opens a row, and otherwise it goes to the remainder. Over the integers the leading coefficient has to divide too. `div_exact` stops at the first term that would go to the remainder. In an order that is not graded the monomials of a division can pass those of its operands (`x²` by `x − y^200` in the lexicographic order leaves `y^400`): when a field overflows the division starts again with fields twice as wide, and it panics past 64 bits.

**Values.** `eval` and `substitute` are Horner's rule in the first variable, whose coefficients are made by the same rule in the next; `eval_var` makes each power of the value once.

**A prime of one word** keeps its reciprocal (the kernel of `ModPolynomial`): a product is one multiplication and a reduction by two more, with no division.

## Limits

- An exponent, and every field of a key (a total or weighted degree), is below `2⁶⁴`; an operation whose result passes that panics.
- `mul_dense` panics when the box of the product has more than `2³¹` monomials.
- `to_univariate` makes a dense polynomial: its length is the degree plus one.
- `div_rem` over the integers takes a term only where the leading coefficient divides it; FLINT's `fmpz_mpoly_divrem_ideal` divides the coefficients with a remainder instead. The two agree for divisors that lead with ±1 and for exact divisions.
- `content` is the content of the coefficients. The content with respect to a variable, a greatest common divisor of polynomials, is [`content_in`](mpoly_gcd.md).
- The operations run on one thread.

## Speed

On an Apple M4 Max, one thread, release build, the best of three runs; integer coefficients below 1000 unless said. No other library was timed on these cases: the two columns are this library's two products.

| Product | Heap | Dense |
| --- | ---: | ---: |
| `(1+x+y+z+t)^8` by itself plus 1: 495 × 495 terms, 4,845 in the product | 10.7 ms | 3.4 ms |
| `(1+x+y+z+t)^12` by itself plus 1: 1,820 × 1,820 terms, 20,475 in the product | 130.5 ms | 17.9 ms |
| Sparse, 4 variables, exponents below 1000: 100 × 100 terms | 0.66 ms | |
| Sparse: 1,000 × 1,000 terms, 1,000,000 in the product | 77.4 ms | |
| Sparse: 3,000 × 3,000 terms | 803 ms | |
| Dense, 3 variables of degree 12: 2,194 × 2,195 terms | 186.7 ms | 1.6 ms |
| The same modulo `2⁶¹ − 1`: 2,197 × 2,197 terms | 65.4 ms | 1.3 ms |
| 3 variables of degree 12, an eighth of the monomials: 282 × 263 terms, 4.75 pairs a monomial of the box | 5.2 ms | 1.3 ms |
| 3 variables of degree 12, a thirty-second: 73 × 62 terms, 0.29 pairs a monomial of the box | 0.33 ms | 0.73 ms |

| Division | Heap |
| --- | ---: |
| The product of 4,845 terms by `(1+x+y+z+t)^8`, exact | 11.5 ms |
| The product of 20,475 terms by `(1+x+y+z+t)^12`, exact | 138.4 ms |
| The sparse product of 10,000 terms by a factor of 100 terms, exact | 0.93 ms |
| The sparse product of 1,000,000 terms by a factor of 1,000 terms, exact | 95.5 ms |

The last two rows of the products are on either side of the rule of `*`: at 4.75 pairs a monomial of the box the dense product is the faster, at 0.29 the heap.

## Verification

| What | Against | How |
| --- | --- | --- |
| Products, divisions, powers, derivatives, values | FLINT 3.6 (`fmpz_mpoly`, `fmpq_mpoly`, `nmod_mpoly`, `fmpz_mod_mpoly`), 140 cases in `lib/tests/math/mpoly/data/flint_arith.txt`, made by `flint_arith.c` and `flint_arith.py` beside it | 40 products (30 sparse with exponents below 7, 200 and 40,000, and 10 of up to 27 terms with exponents below 3), 40 divisions by 1, 2 and 3 divisors (`divrem_ideal`), 10 exact quotients (`divides`), 10 fifth powers, 20 derivatives and 20 values, in the lexicographic, graded lexicographic and graded reverse lexicographic orders; over the integers and the rationals in three variables, the primes `2⁶⁴ − 59`, `2⁶¹ − 1` and 7 in two to four variables, and `2⁸⁹ − 1` (graded reverse lexicographic only). All agree |
| The two products | Each other, on the same cases | Each product is made by `*` and by the heap in both orders of the operands, and by packing too where the total degrees are at most 24 (the 20 of exponents below 7 and below 3) |
| The divisions | FLINT, on the same cases | Both the remainder and every quotient are the same, as FLINT gives a term to the first divisor that takes it too. The divisors over the integers are made to lead with 1 |
| A prime of one word | The two rings | The cases of a prime of one word run in the `u64` ring and in the `Residue` ring |
| The heap product | The definition: every term by every term into a map, with the coefficient type's own arithmetic | The four coefficient types, one to four variables, six orders and exponents that make the fields 8, 16, 32 and 64 bits wide; the dense product against the heap product and against the definition |
| The division | The plain division, term by term, and its own conditions | The sum, no term of the remainder divisible, the leading monomials bounded, for the four types |
| Identities | – | Values of sums and products, substitution of the variables and of constants, the composition, Leibniz's rule, the two ways between the coefficient types, the view in one variable against `Polynomial` and `ModPolynomial` |

The tests are `cargo test --test math -- mpoly::arith mpoly::basic`.
