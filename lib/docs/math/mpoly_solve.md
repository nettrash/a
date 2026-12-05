[A](../../../README.md) › [Math](../../../README.md#math) › [Multivariate polynomials](mpoly.md)

# Change of order and solving of systems

A system of polynomial equations with finitely many solutions has an ideal of dimension 0: the quotient of the ring by it is a space of a finite dimension `D`, the number of the solutions counted with their multiplicities, and the monomials that no leading monomial of a Gröbner basis divides (the standard monomials) are a basis of it. Everything here is linear algebra in that space: the change of the monomial order of a basis (FGLM), the minimal polynomial of an element, the parametrisation of the solutions by one variable, and from it the solutions themselves — exact rational ones, real ones in boxes that are certain, complex ones in rectangles that are certain, and the points over a prime field.

Everything on this page is of `a::math::mpoly` and starts from a [Gröbner basis](mpoly_groebner.md).

## Examples

```rust
use a::math::mpoly::{Order, Ring, Solutions, groebner_basis, solve, solve_prime_field};
use a::math::rational::Rational;

let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
let f = [r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()];

// The change of order of a basis, and what is read from the lexicographic one.
let g = groebner_basis(&r, &f);
let lex = g.to_lex().unwrap();
let text: Vec<String> = lex.polynomials().iter().map(|p| p.to_string()).collect();
assert_eq!(text, ["y^4 - 5*y^2 + 4", "x + 1/2*y^3 - 5/2*y"]);
let (m, h) = lex.shape_position().unwrap();
assert_eq!((m.to_string(), h[0].to_string()), ("x^4 - 5*x^2 + 4".into(), "-1/2*x^3 + 5/2*x".into()));
assert_eq!(g.eliminant(0).to_string(), "x^4 - 5*x^2 + 4");
let sum = g.minimal_polynomial(&r.parse("x + y").unwrap()).unwrap();
assert_eq!(sum.to_string(), "x^2 - 9");

// The solutions of the system.
let found = solve(&r, &f).finite().unwrap();
assert_eq!((found.degree(), found.count(), found.count_real()), (4, 4, 4));
let exact = found.rational_solutions();
// The form is y: the solution of its smallest value comes first.
assert_eq!(exact[0], [Rational::from(-1), Rational::from(-2)]);

// A circle and a parabola: two real points and two that are not, none of them rational.
let f = [r.parse("x^2 + y^2 - 1").unwrap(), r.parse("y - x^2").unwrap()];
let found = solve(&r, &f).finite().unwrap();
assert_eq!((found.degree(), found.count_real()), (4, 2));
assert!(found.rational_solutions().is_empty());
// Boxes of a width of at most 2^-64 around the real solutions, the smallest parameter first.
let mut real = found.real_solutions(64);
let golden = (5f64.sqrt() - 1.0) / 2.0;
assert!((real[0].midpoint()[0].to_f64() + golden.sqrt()).abs() < 1e-15);
assert!((real[1].midpoint()[1].to_f64() - golden).abs() < 1e-15);
real[0].refine(200);
assert!(real[0].width().to_f64() < 1e-60);

// What has not finitely many solutions.
assert!(matches!(solve(&r, &[r.parse("x*y").unwrap()]), Solutions::PositiveDimension(1)));
assert!(matches!(solve(&r, &[r.var(0), r.parse("x - 1").unwrap()]), Solutions::Empty));
// A double point: the origin three times, counted with its multiplicity.
let f = [r.parse("x^2").unwrap(), r.parse("x*y").unwrap(), r.parse("y^2").unwrap()];
let found = solve(&r, &f).finite().unwrap();
assert_eq!((found.degree(), found.count(), found.is_radical()), (3, 1, false));

// Over the field of 13 elements.
let f13 = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 13).unwrap();
let f = [f13.parse("x^2 + y^2 - 5").unwrap(), f13.parse("x*y - 2").unwrap()];
let found = solve_prime_field(&f13, &f).finite().unwrap();
assert_eq!(found.points(), [[1, 2], [2, 1], [11, 12], [12, 11]]);
```

The complex solutions need the `float` feature as well:

```rust
use a::math::mpoly::{Order, Ring, solve};
use a::math::rational::Rational;

let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
let f = [r.parse("x^2 + y^2 - 1").unwrap(), r.parse("y - x^2").unwrap()];
let all = solve(&r, &f).finite().unwrap().complex_solutions(40);
// The real solutions come first; then x = ±i·1.2720…, y = −1.6180….
assert_eq!(all.iter().filter(|s| s.is_real()).count(), 2);
let z = all[2].to_f64();
assert!(z[0].re == 0.0 && (z[0].im.abs() - 1.272019649514069).abs() < 1e-11);
assert!((z[1].re + 1.618033988749895).abs() < 1e-11 && z[1].im == 0.0);
```

## Change of order

| Method of `GroebnerBasis<T>` | Meaning |
| --- | --- |
| `convert(&target_ring)` | the reduced basis of the same ideal for the order of `target_ring`; `None` if the dimension of the ideal is positive |
| `to_lex()` | the same for the lexicographic order of the same variables |
| `shape_position()` | `Some((f, [h₁ … h_{n−1}]))` if this basis is `x₁ − h₁(x_n), …, x_{n−1} − h_{n−1}(x_n), f(x_n)`, as the lexicographic basis of a radical ideal is when the last variable separates its zeros; `None` for a basis of any other shape, a graded one of the same ideal included |
| `is_shape_position()` | whether it is |
| `minimal_polynomial(&h)` | the monic polynomial `m` of the least degree with `m(h)` in the ideal; `None` if the dimension is positive |
| `eliminant(v)` | the minimal polynomial of the variable `v`: the generator of the ideal's polynomials in `v` alone |

The source and the target may have any orders — lexicographic, graded, graded reverse, weighted, by blocks — and the target ring may have the variables in another sequence; it must have the same variables and the same coefficients (the methods panic otherwise). The coefficients are the fields of the Gröbner bases: `Rational`, `u64` with a prime of one word, `Residue` with a prime of any size. The ideal of the whole ring converts to the basis `[1]`.

The method is that of Faugère, Gianni, Lazard and Mora. The standard monomials of the source basis are listed, and for each variable the matrix of the product by it on them: a product that is a standard monomial again is a unit column, one that is a leading monomial of the basis is the tail of that element, and every other one is the product of a variable and a column that is known already, taken in ascending order, so that no division is needed. The monomials are then taken in the target order, from 1 on, each as the product of a variable and an earlier one; its vector is reduced by those of the earlier ones (an echelon form that remembers the combinations). A vector that is independent makes a standard monomial of the target; one that depends on the earlier ones makes an element of the target basis, and its multiples are not looked at again. The cost is `O(n·D³)` operations of the field.

Over a prime field this is done with the arithmetic of the field. Over the rationals it is done modulo primes of one word, from just below `2⁶³` down, and the results are joined by the Chinese remainder theorem and turned into fractions (`Rational::reconstruct`), tried after 1, 2, 3, … primes with steps that grow by a quarter. A candidate must first agree with the image at one more prime, and is then proved:

- A prime is not used if it divides a denominator of the source basis. Otherwise the source basis modulo the prime is a Gröbner basis of the same standard monomials.
- Of two images with different lists of standard monomials of the target, the one whose list is smaller, compared as sorted lists in the target order, is the right one or nearer to it: the images of the other are thrown away. Images of the same list as the true one are the true basis modulo the prime.
- A candidate in shape position is proved by putting `xᵢ = hᵢ(x_n)` into the elements of the source basis and reducing modulo `f`: all are 0. Then the ideal of the candidate holds the ideal; the candidate is a Gröbner basis because its leading monomials are powers of different variables; and both have `D` standard monomials, so the ideals are equal.
- Any other candidate is proved by the normal forms of its elements by the source basis, which are 0, and by the number of its standard monomials, which is `D`: an ideal inside the given one whose quotient has the same dimension is the given one, and a set of elements of an ideal whose leading monomials leave `D` monomials is a Gröbner basis of it.

A candidate that fails its proof is remembered and more primes are taken. The result is never a matter of probability.

The same linear algebra with the arithmetic of the rationals themselves (no primes) is kept for the tests, as a second way to the same answer; it is not public. It is faster on small ideals and on some that are not in shape position, and slower by a growing factor where the numbers grow: see [the table](#speed). The choice between the two was not tuned.

`minimal_polynomial` reduces the powers of the normal form of `h` in the same way until one depends on those before it. Over the rationals it is lifted from primes like a basis; the image of the greatest degree is the right one, and the candidate is proved by its value at `h` with normal forms by the basis, which is 0, the degree being a lower bound already.

## Solving over the rationals

| Function or method | Meaning |
| --- | --- |
| `solve(&ring, &generators)` | the solutions of `generators = 0` over the rationals, in the complex numbers, as a `Solutions<ZeroDimensional>` |
| `GroebnerBasis<Rational>::solve()` | the same for the ideal of a basis |
| `Solutions::Empty` | no solution in the complex numbers: the ideal is the whole ring |
| `Solutions::PositiveDimension(d)` | infinitely many: a set of the dimension `d` |
| `Solutions::Finite(z)` | finitely many; `finite()` gives `Some(z)`, `dimension()` gives 0, `d` or `None` |

| Method of `ZeroDimensional` | Meaning |
| --- | --- |
| `degree()` | the number of the solutions with their multiplicities |
| `count()` | the number of the different complex solutions |
| `is_radical()` | whether every solution is simple |
| `count_real()` | the number of the different real solutions |
| `parametrisation()` | the rational parametrisation, below |
| `rational_solutions()` | the solutions with rational coordinates, exact, by ascending values of the form |
| `real_solutions(bits)` | the real solutions as `RealSolution`s: boxes of a width of at most `2^-bits` |
| `complex_solutions(bits)` | all the solutions as `ComplexSolution`s: rectangles of sides of at most `2^-bits` (feature `float`) |

The `Parametrisation` is a rational univariate representation: a linear form `t = Σ cᵢxᵢ` with integer coefficients that takes a different value at each solution (`form()`), the square-free primitive integer polynomial `f` whose roots are those values (`polynomial()`), and for each variable a polynomial `gᵢ` of a smaller degree with `xᵢ = gᵢ(θ) / f′(θ)` at the solution of the root `θ` (`numerators()`, `denominator()`). `coordinate(v)` is the same coordinate as a polynomial in `θ` alone, with longer coefficients. `multiplicities()` gives the factors of `f` by the multiplicities of their roots.

How it is found:

1. The Gröbner basis for the graded reverse lexicographic order gives the structure: the whole ring, a positive dimension, or the degree `D`.
2. Linear forms are tried in a fixed sequence: the last variable, the one before it, … the first, and then `x_n + j·x_{n−1} + j²·x_{n−2} + …` for `j = 1, −1, 2, −2, …`. A form is taken if its powers `1, t, …, t^{D−1}` are independent in the quotient modulo a prime, which proves that they are independent over the rationals: the form then generates the quotient, and the quotient is the ring of the polynomials in `t` modulo the minimal polynomial `m` of `t`, of the degree `D`.
3. Modulo each prime `m` and the coordinates `hᵢ` with `xᵢ = hᵢ(t)` come from the echelon form of the powers. The shorter `gᵢ = hᵢ·m′ mod m` are lifted with `m`. If `m` is square-free the candidate is proved by the given generators, which must be 0 at `xᵢ = gᵢ/m′` modulo `m` (computed on integer polynomials with a common denominator, by pseudo-division), and by the form, which must be `t` there. If `m` has repeated roots the `hᵢ` are lifted themselves and proved the same way without the denominator. Either proof gives a map of the quotient onto the polynomials modulo `m` that sends the form to `t`; both spaces have the dimension `D`, so it is an isomorphism. The solutions are then the roots of `m`, one for one, each with the multiplicity it has in `m`: `f` is the square-free part of `m`, and the multiplicities are those of the square-free factorisation.
4. No form generates the quotient of an ideal with a solution whose multiplicity is not along one direction, as the double point `x² = x·y = y² = 0`. If none of the first `n + 4` forms does, the ideal is replaced by its radical: the square-free part of the eliminant of every variable is added (Seidenberg's lemma) and a new basis is made. Every form that separates the solutions generates the quotient of the radical, and step 3 is done there. The multiplicities are found apart, from the characteristic polynomial of the product by the form in the first quotient modulo one prime at which `f` stays square-free of its degree: the power of an irreducible factor of `f` in it is the multiplicity of its roots.

The real solutions are the real roots of `f`. They are isolated by `Polynomial::real_root_intervals`, narrowed by bisection with exact signs, and the coordinates are the values of `gᵢ/f′` on the interval of the root in exact interval arithmetic on rationals, the interval being narrowed until every coordinate is within `2^-bits`. The bounds are then rounded outwards to short fractions. A root of `f` that the isolation or a bisection lands on gives a solution that is exact (`exact()`), its intervals points; a rational root that they do not land on, as `1/3`, stays in an interval like any other, and `rational_solutions` is what finds every rational solution, from the linear factors of `f`. The boxes of different solutions do not meet: they are narrowed further if they do. `RealSolution::refine(bits)` narrows one solution later without solving again; `coordinates()`, `midpoint()`, `width()`, `parameter()` and `multiplicity()` read it.

What is certain for a real solution: the system has exactly one solution in the box, it is real, its multiplicity is the one given, and no other solution, real or complex, is in the box of another real solution. `count_real()` is exact.

The complex solutions start from `Polynomial::complex_roots`, whose discs are certain and isolate the roots; a disc is put into a rectangle with rational sides, the coordinates are the values of `gᵢ/f′` on it in exact rectangle arithmetic, and the precision of the roots is doubled until every rectangle is narrow enough and the boxes of different solutions do not meet. What is certain for a complex solution: exactly one solution of the system is in its box, with the multiplicity given; `is_real()` is exact (a real solution has imaginary parts that are exactly 0, and its real parts come from the real method); the list holds every solution once. `ComplexBox` has `re()`, `im()` and `midpoint()`; `ComplexSolution::to_f64()` gives the middles in double precision, which are approximate as every double is.

## Solving over a prime field

| Function or method | Meaning |
| --- | --- |
| `solve_prime_field(&ring, &generators)` | the solutions over the field of a prime of one word, as a `Solutions<FieldPoints>` |
| `GroebnerBasis<u64>::solve()` | the same for the ideal of a basis |
| `FieldPoints::degree()` | the number of the solutions in the algebraic closure, with multiplicities |
| `FieldPoints::points()` | the solutions with all the coordinates in the field, each once, sorted |

The lexicographic basis is made by the change of order. Its polynomials in the last variable alone have a generator whose roots in the field are found by `ModPolynomial::roots`; each root is put into the rest of the basis, the polynomials in the next variable alone that this gives have a common divisor whose roots are found, and so on to the first variable (the extension theorem makes every partial solution of a zero-dimensional lexicographic basis extend in the closure; those that do not extend in the field itself drop out).

## Limits

- The solutions are found for ideals of the dimension 0 only; for the others the dimension is given and nothing else.
- Over a prime field only the points of the field itself are listed, without their multiplicities; there are no extension fields. Fields of a prime of more than one word (`Residue`) have the change of order, the minimal polynomials and the shape position, but not `solve`.
- The cost of the change of order is cubic in the degree `D`, and over the rationals the proof of the result costs more than the result on most of the systems measured. A dense quotient of a degree in the hundreds takes seconds over the rationals.
- The complex solutions are slow next to the real ones: 156 solutions of cyclic-6 at 64 bits take 106 s, the 24 real ones 0.8 s.
- The parametrisation is found from scratch: nothing is kept between `solve` and a later `to_lex` of the same basis.
- The multiplicity of a solution is a number; the structure of the local ring is not given.

## Speed

Apple M4 Max, one thread, release build, the time of one call; the times of the first version, before the pass that tunes it. `D` is the degree of the ideal. The first columns are the change of a graded reverse lexicographic basis to the lexicographic order over the rationals: `convert` (modular with its proof), the same in the arithmetic of the rationals, which is kept for the tests and is not public, Singular's `fglm`, and `convert` modulo 2⁶⁴ − 59. Singular's times are whole milliseconds of its own timer.

| System | D | shape position | `to_lex` over Q | exact over Q | Singular `fglm` | `to_lex` mod p |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| katsura-4 | 16 | yes | 3.2 ms | 2.3 ms | 1 ms | 0.08 ms |
| katsura-5 | 32 | yes | 28 ms | 64 ms | 22 ms | 0.21 ms |
| katsura-6 | 64 | yes | 0.75 s | 2.6 s | 0.81 s | 0.76 ms |
| eco-6 | 16 | yes | 1.7 ms | 1.0 ms | 1 ms | 0.09 ms |
| eco-7 | 32 | yes | 12.6 ms | 31.8 ms | 10 ms | 0.27 ms |
| cyclic-5 | 70 | no | 1.3 ms | 0.8 ms | 1 ms | 0.26 ms |
| cyclic-6 | 156 | no | 65 ms | 15.5 ms | 23 ms | 1.1 ms |
| noon-4 | 73 | no | 116 ms | 29 ms | 27 ms | 0.37 ms |
| noon-5 | 233 | no | 9.6 s | 3.1 s | 1.4 s | 5.3 ms |

Solving: `GroebnerBasis::solve` on the graded reverse lexicographic basis (the parametrisation with its proof), `real_solutions(64)` and `complex_solutions(64)` after it, and the whole run of msolve from the generators (its own basis, parametrisation and real roots at its default precision, started as a process, `-t 1`).

| System | D | real | `solve` | `real_solutions(64)` | `complex_solutions(64)` | msolve, whole |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| katsura-4 | 16 | 12 | 3.3 ms | 8.4 ms | 23 ms | 12 ms |
| katsura-5 | 32 | 16 | 22 ms | 42 ms | 0.27 s | 12 ms |
| katsura-6 | 64 | 32 | 0.55 s | 0.37 s | 2.5 s | 24 ms |
| eco-6 | 16 | 4 | 3.0 ms | 1.3 ms | 50 ms | 12 ms |
| eco-7 | 32 | 8 | 14 ms | 14 ms | 0.40 s | 12 ms |
| cyclic-5 | 70 | 10 | 25 ms | 56 ms | 3.2 s | 24 ms |
| cyclic-6 | 156 | 24 | 0.46 s | 0.79 s | 106 s | 90 ms |
| noon-4 | 73 | 15 | 0.38 s | 0.19 s | 3.3 s | 24 ms |

The times of msolve include the start of the process, about 10 ms, and do not include a proof of the result. On the larger systems msolve is 5 to 25 times faster on the parametrisation; the change of order over the rationals is level with Singular in shape position and 3 to 7 times slower out of it, where the proof by normal forms is most of the time.

## Verification

The reference data is `lib/tests/math/mpoly/data/solve.txt` (84 KB), made by `solve_data.py` beside it from Singular 4.4.1 (`std`, `fglm`, `vdim`, `dim`) and msolve 0.11.0 (`-P 1`, with generators expanded first).

- Change of order against Singular's `fglm`: 34 bases, to the lexicographic order from graded reverse lexicographic bases of Katsura-2 to 5, cyclic-3 and 5, eco-4 to 6, noon-3 and 4 and smaller systems, the polynomials equal term by term.
- Change of order against `groebner_basis`: every basis of dimension 0 of the reference file of the Gröbner bases to every other order of the same system, 699 conversions; every pair of the orders lexicographic, graded lexicographic, graded reverse lexicographic, weighted and by blocks over the rationals, the primes 2, 3, 65521, 2147483647, 2⁶⁴ − 59 and 2⁸⁹ − 1, 1407 conversions; 650 conversions of random systems with fixed seeds (random polynomials, and products of ideals of random points, over the rationals and modulo 65521), the result equal to the basis that `groebner_basis` makes in the target ring. On the 34 bases of Singular the arithmetic of the rationals themselves gives the same as well. Cyclic-4 and the other ideals of a positive dimension give `None`; the whole ring, the zero ideal, one variable, a single point, a target with the variables in another sequence are covered.
- Unlucky and small primes: the computations over the rationals are run with chosen small primes before their own (a hook for the tests). The ideal of `x − 105·y`, `y² − 2` with the primes 3, 5, 7 first has standard monomials of another shape modulo each of them; four systems are converted between all 25 pairs of orders with the primes 2 to 31 first; twelve systems are solved with the primes 2 to 37 first. The results are the same.
- Structure against Singular: the dimension and the degree of 40 systems, 33 of them of dimension 0, the others of positive dimensions or without solutions.
- Parametrisations against msolve on the 33 systems: the square-free part of the minimal polynomial of msolve's form, found here, is msolve's polynomial on all of them, and on those of at most 24 solutions its coordinates are compared exactly with ours (composed with its form modulo `f`). On one system, a point of the multiplicity 2 with two simple points, msolve 0.11.0 takes a form that does not separate the solutions and gives a polynomial of degree 2 for the 3 of them; that case is checked by hand in the tests.
- Parametrisations by themselves: the generators are 0 at `xᵢ = hᵢ(t)` modulo `f`, the form is `t`, `f` is square-free and primitive, on every finite system of at most 24 solutions.
- Real boxes: on each system the number of the real solutions is that of msolve; every generator has 0 in its exact interval value on every box; the boxes do not meet; every box of msolve meets exactly one of ours (all the systems but the one above); `refine` by 60 bits more gives a box inside the box before, on which the generators have 0 again. The boxes are of 70 bits, of 20 on the systems of more than 24 solutions.
- Complex rectangles: every generator has 0 in its exact rectangle value on every box, the boxes do not meet, their number is `count()`, their multiplicities add up to `degree()`, and the real ones come first, in the sequence of `real_solutions` and meeting its boxes; at 40 bits on every finite system of at most 24 solutions.
- Multiplicities against local rings worked by hand: double and triple points along a line, the double point `x² = x·y = y² = 0` alone and with simple points, points with irrational coordinates and multiplicities, a curvilinear point of the multiplicity 4.
- Systems made from chosen points (the ideal of a set of points by intersection): the rational solutions are the points, for sets whose variables all fail to separate them.
- Prime fields: the points against a search of the whole space for the primes 2, 3, 5, 7, 11 and 13 on more than 40 finite systems; for 65521, 2³¹ − 1 and 2⁶⁴ − 59 the points are put back into the generators and counted against the degree.
- Minimal polynomials and eliminants: `m(h)` has the normal form 0, no polynomial of a smaller degree has (the powers below the degree are independent, by the exact arithmetic); the eliminants over the rationals equal those read from the lexicographic bases.
- Miri runs the tests of both files on cut sizes.

The tests are `cargo test --test math -- mpoly::fglm mpoly::solve`.
