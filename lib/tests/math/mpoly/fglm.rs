//! The change of order of zero-dimensional ideals: against Singular's `fglm`
//! (`data/solve.txt`, made by `data/solve_data.py`), against the reduced bases that Singular
//! computed for each order (`data/groebner.txt`), and against the bases computed directly in
//! the target order, for every pair of orders, over the rationals and over prime fields.

use super::solve::cases;
use a::math::mpoly::{
    Field, GroebnerBasis, MPolynomial, Order, Residue, Ring, fglm_testing, groebner_basis,
};
use a::math::numbers::Number;
use a::math::rational::Rational;
use std::collections::{BTreeMap, HashMap};

const BASES: &str = include_str!("data/groebner.txt");

fn polys<T: Field>(ring: &Ring<T>, text: &str) -> Vec<MPolynomial<T>> {
    text.split(';')
        .filter(|s| !s.is_empty())
        .map(|s| ring.parse(s).unwrap_or_else(|e| panic!("{s}: {e}")))
        .collect()
}

/// `p` over its leading coefficient, by the ring's own text.
fn monic<T: Field>(p: &MPolynomial<T>) -> MPolynomial<T> {
    let lead = p.ring().constant(p.leading_coeff().unwrap().clone());
    p.ring().parse(&format!("({p})/({lead})")).unwrap()
}

/// The polynomials of `text`, monic, are those of the basis.
fn same_basis<T: Field>(g: &GroebnerBasis<T>, text: &str, name: &str) {
    let expected: Vec<MPolynomial<T>> = polys(g.ring(), text)
        .iter()
        .filter(|p| !p.is_zero())
        .map(monic)
        .collect();
    assert_eq!(g.len(), expected.len(), "{name}: the size of the basis");
    for p in &expected {
        assert!(g.polynomials().contains(p), "{name}: {p} is of the basis");
    }
}

fn order_of(text: &str) -> Order {
    let list = |s: &str| {
        s.split(',')
            .map(|x| x.parse::<u64>().unwrap())
            .collect::<Vec<_>>()
    };
    match text.split_once(':') {
        None => match text {
            "lex" => Order::Lex,
            "glex" => Order::GradedLex,
            "grevlex" => Order::GradedRevLex,
            other => panic!("an order of the data: {other}"),
        },
        Some(("weighted", w)) => Order::Weighted(list(w)),
        Some(("blocks", b)) => Order::Blocks(list(b).into_iter().map(|x| x as usize).collect()),
        Some(other) => panic!("an order of the data: {other:?}"),
    }
}

/// The five kinds of orders, for `n` variables.
fn orders(n: usize) -> Vec<Order> {
    let mut all = vec![Order::Lex, Order::GradedLex, Order::GradedRevLex];
    all.push(Order::Weighted((1..=n as u64).rev().collect()));
    if n >= 2 {
        all.push(Order::Blocks(vec![1, n - 1]));
    } else {
        all.push(Order::Blocks(vec![n]));
    }
    all
}

/// The ring of a characteristic: the rationals, a prime of one word, or a prime of any size.
trait Make: Field {
    fn ring(names: &[&str], order: Order, p: &Number) -> Ring<Self>;
}

impl Make for Rational {
    fn ring(names: &[&str], order: Order, _: &Number) -> Ring<Rational> {
        Ring::new(names, order)
    }
}

impl Make for u64 {
    fn ring(names: &[&str], order: Order, p: &Number) -> Ring<u64> {
        Ring::modulo(names, order, u64::try_from(p).unwrap()).unwrap()
    }
}

impl Make for Residue {
    fn ring(names: &[&str], order: Order, p: &Number) -> Ring<Residue> {
        Ring::modulo_number(names, order, p).unwrap()
    }
}

/// The change from each of `from` to each of `to` gives the basis computed in the target
/// order; the number of conversions of zero-dimensional ideals.
fn all_pairs<T: Make>(
    names: &[&str],
    gens: &[&str],
    p: &Number,
    from: &[Order],
    to: &[Order],
) -> usize {
    let mut done = 0;
    let direct: Vec<GroebnerBasis<T>> = to
        .iter()
        .map(|order| {
            let ring = T::ring(names, order.clone(), p);
            groebner_basis(&ring, &polys(&ring, &gens.join(";")))
        })
        .collect();
    for source in from {
        let ring = T::ring(names, source.clone(), p);
        let basis = groebner_basis(&ring, &polys(&ring, &gens.join(";")));
        for want in &direct {
            let what = format!(
                "{gens:?} modulo {p}, {source:?} to {:?}",
                want.ring().order()
            );
            let got = basis.convert(want.ring());
            if want.is_whole_ring() || want.is_zero_dimensional() {
                assert!(got.as_ref() == Some(want), "{what}");
                assert_eq!(got.unwrap().to_lex(), want.to_lex(), "{what}");
                done += usize::from(want.is_zero_dimensional());
            } else {
                assert!(got.is_none(), "{what}: not zero-dimensional");
                assert!(basis.to_lex().is_none());
            }
        }
    }
    done
}

#[test]
fn changes_of_order_are_those_of_singular() {
    const SMALL: [&str; 2] = ["fglm katsura-2 0", "fglm conics 65521"];
    let mut done = 0;
    for case in cases("fglm") {
        let name = case["case"];
        if cfg!(miri) && !SMALL.contains(&name) {
            continue;
        }
        let names: Vec<&str> = case["vars"].split(',').collect();
        let vdim: usize = case["vdim"].parse().unwrap();
        let p: Number = case["char"].parse().unwrap();
        fn check<T: Make>(names: &[&str], case: &HashMap<&str, &str>, p: &Number, vdim: usize) {
            let name = case["case"];
            let ring = T::ring(names, Order::GradedRevLex, p);
            let basis = groebner_basis(&ring, &polys(&ring, case["gens"]));
            assert_eq!(basis.standard_monomials().unwrap().len(), vdim, "{name}");
            let lex = basis.to_lex().unwrap();
            same_basis(&lex, case["lex"], name);
            assert!(lex.ring().order() == &Order::Lex && lex.ring().names() == ring.names());
            assert_eq!(lex.standard_monomials().unwrap().len(), vdim, "{name}");
            // The shape position is what the leading monomials say.
            let leads = lex.leading_monomials();
            let n = names.len();
            let shape = leads.len() == n
                && leads[1..]
                    .iter()
                    .all(|l| l.iter().sum::<u64>() == 1 && l[n - 1] == 0);
            assert_eq!(lex.is_shape_position(), shape, "{name}");
            // And back.
            assert!(lex.convert(&ring).unwrap() == basis, "{name}: back");
        }
        if p.is_zero() {
            check::<Rational>(&names, &case, &p, vdim);
            if vdim <= 16 {
                let ring = Ring::<Rational>::new(&names, Order::GradedRevLex);
                let basis = groebner_basis(&ring, &polys(&ring, case["gens"]));
                let exact = fglm_testing::convert_exact(&basis, &ring.with_order(Order::Lex));
                same_basis(&exact.unwrap(), case["lex"], name);
            }
        } else {
            check::<u64>(&names, &case, &p, vdim);
            if vdim <= 16 {
                check::<Residue>(&names, &case, &p, vdim);
            }
        }
        done += 1;
    }
    assert!(done >= if cfg!(miri) { 2 } else { 34 }, "{done} cases");
}

#[test]
fn every_pair_of_the_reference_bases() {
    // The cases of Singular by their systems and characteristics: the basis of each order.
    type Group = Vec<HashMap<&'static str, &'static str>>;
    let mut groups: BTreeMap<(&str, &str), Group> = BTreeMap::new();
    let mut case: HashMap<&'static str, &'static str> = HashMap::new();
    for line in BASES.lines().filter(|l| !l.starts_with('#')) {
        if line == "end" {
            let done = core::mem::take(&mut case);
            if done["tool"] == "singular" && done.contains_key("vdim") {
                let system = done["case"].split(' ').next().unwrap();
                groups.entry((system, done["char"])).or_default().push(done);
            }
        } else {
            let (key, value) = line.split_once(' ').unwrap_or((line, ""));
            case.insert(key, value);
        }
    }
    fn group<T: Make>(cases: &[HashMap<&str, &str>], p: &Number) -> usize {
        let names: Vec<&str> = cases[0]["vars"].split(',').collect();
        let finite = cases[0]["vdim"] != "-1";
        let whole = cases[0]["dim"] == "-1";
        let mut done = 0;
        for source in cases {
            let ring = T::ring(&names, order_of(source["order"]), p);
            let basis = groebner_basis(&ring, &polys(&ring, source["gens"]));
            for target in cases {
                let name = format!("{} to {}", source["case"], target["order"]);
                let got = basis.convert(&ring.with_order(order_of(target["order"])));
                if finite || whole {
                    same_basis(&got.unwrap(), target["basis"], &name);
                    done += 1;
                } else {
                    assert!(got.is_none(), "{name}");
                }
            }
        }
        done
    }
    let mut done = 0;
    for ((system, char), cases) in &groups {
        let large = ["katsura-5", "noon-4", "cyclic-5", "katsura-4"].contains(system);
        if cfg!(miri) && !(*system == "katsura-2" && *char == "3") {
            continue;
        }
        let p: Number = char.parse().unwrap();
        if p.is_zero() {
            done += group::<Rational>(cases, &p);
        } else {
            done += group::<u64>(cases, &p);
            if !large {
                done += group::<Residue>(cases, &p);
            }
        }
    }
    assert!(
        done >= if cfg!(miri) { 8 } else { 690 },
        "{done} conversions"
    );
}

#[test]
fn every_pair_of_orders_over_every_field() {
    let systems: [(&[&str], &[&str]); 8] = [
        (
            &["x", "y"],
            &["x^2 + 3*x*y - y^2 - 7", "2*x^2 - x*y + 5*y^2 - 3*x - 11"],
        ),
        (&["x", "y", "z"], &["x^2", "x*y", "y^2", "z^3 - z"]),
        (
            &["x", "y", "z"],
            &["x + y + z", "x*y + y*z + z*x", "x*y*z - 1"],
        ),
        (
            &["x", "y", "z"],
            &["x^2 + y + z - 1", "x + y^2 + z - 1", "x + y + z^2 - 1"],
        ),
        (
            &["a", "b", "c", "d"],
            &[
                "(a + a*b + b*c)*d - 1",
                "(b + a*c)*d - 2",
                "c*d - 3",
                "a + b + c + 1",
            ],
        ),
        (
            &["a", "b", "c"],
            &[
                "10*a*(b^2 + c^2) - 11*a + 10",
                "10*b*(a^2 + c^2) - 11*b + 10",
                "10*c*(a^2 + b^2) - 11*c + 10",
            ],
        ),
        (&["x"], &["x^4 - 3*x + 1"]),
        (&["x", "y", "z"], &["2*x - 3", "5*y + x - 1", "z - x*y"]),
    ];
    let primes: Vec<Number> = ["2", "3", "65521", "2147483647", "18446744073709551557"]
        .iter()
        .map(|s| s.parse().unwrap())
        .collect();
    let big: Number = "618970019642690137449562111".parse().unwrap();
    let count = if cfg!(miri) { 1 } else { systems.len() };
    let mut done = 0;
    for (names, gens) in &systems[..count] {
        let all = orders(names.len());
        let all = if cfg!(miri) { &all[..2] } else { &all[..] };
        done += all_pairs::<Rational>(names, gens, &Number::default(), all, all);
        for p in &primes {
            done += all_pairs::<u64>(names, gens, p, all, all);
            if cfg!(miri) {
                break;
            }
        }
        if !cfg!(miri) {
            done += all_pairs::<Residue>(names, gens, &big, all, all);
            done += all_pairs::<Residue>(names, gens, &primes[1], &all[1..3], &all[..2]);
        }
    }
    assert!(
        done >= if cfg!(miri) { 8 } else { 1400 },
        "{done} conversions"
    );
}

/// A generator of numbers that is the same on every run.
struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }

    /// A polynomial of the degree `degree` with every monomial and small coefficients.
    fn dense(&mut self, names: &[&str], degree: u64) -> String {
        fn walk(names: &[&str], left: u64, at: usize, monomial: String, out: &mut Vec<String>) {
            if at == names.len() {
                out.push(monomial);
                return;
            }
            for e in 0..=left {
                let next = if e == 0 {
                    monomial.clone()
                } else {
                    format!("{monomial}*{}^{e}", names[at])
                };
                walk(names, left - e, at + 1, next, out);
            }
        }
        let mut monomials = Vec::new();
        walk(names, degree, 0, String::from("1"), &mut monomials);
        monomials
            .iter()
            .map(|m| format!("({})*{m}", self.below(19) as i64 - 9))
            .collect::<Vec<_>>()
            .join(" + ")
    }
}

#[test]
fn random_systems() {
    let mut random = Random(0x2545_f491_4f6c_dd1d);
    let p65521 = Number::from(65521u32);
    let rounds = if cfg!(miri) { 1 } else { 5 };
    let mut done = 0;
    for round in 0..rounds {
        // Dense systems of as many equations as variables: 2 variables of the degrees 2 and
        // 3, or 3 variables of the degree 2.
        let (names, degrees): (&[&str], &[u64]) = if round % 2 == 0 {
            (&["x", "y"], &[2, 3])
        } else {
            (&["x", "y", "z"], &[2, 2, 2])
        };
        let gens: Vec<String> = degrees.iter().map(|&d| random.dense(names, d)).collect();
        let gens: Vec<&str> = gens.iter().map(String::as_str).collect();
        let all = orders(names.len());
        let all = if cfg!(miri) { &all[..2] } else { &all[..] };
        done += all_pairs::<Rational>(names, &gens, &Number::default(), all, all);
        done += all_pairs::<u64>(names, &gens, &p65521, all, all);
    }
    // Points with multiplicities: the ideal of a few points, its square, and its product
    // with the ideal of other points, changed from every order to every order.
    let rounds = if cfg!(miri) { 1 } else { 4 };
    for _ in 0..rounds {
        fn ideals<T: Make>(points: &[Vec<i64>], p: &Number, some: usize) -> usize {
            let names = ["x", "y", "z"];
            let all = orders(3);
            let graded = T::ring(&names, Order::GradedRevLex, p);
            let ideal = |list: &[Vec<i64>]| {
                let mut found: Option<GroebnerBasis<T>> = None;
                for point in list {
                    let gens: Vec<String> = point
                        .iter()
                        .zip(&names)
                        .map(|(c, x)| format!("{x} - ({c})"))
                        .collect();
                    let one = groebner_basis(&graded, &polys(&graded, &gens.join(";")));
                    found = Some(match found {
                        None => one,
                        Some(f) => f.intersection(&one),
                    });
                }
                found.unwrap()
            };
            let (first, second) = (ideal(&points[..some]), ideal(&points[some..]));
            let mut done = 0;
            for basis in [first.product(&first), first.product(&second)] {
                for source in &all {
                    let ring = T::ring(&names, source.clone(), p);
                    let moved: Vec<_> = basis
                        .polynomials()
                        .iter()
                        .map(|g| g.in_ring(&ring))
                        .collect();
                    let from = groebner_basis(&ring, &moved);
                    for target in &all[..if cfg!(miri) { 2 } else { all.len() }] {
                        let to = T::ring(&names, target.clone(), p);
                        let moved: Vec<_> =
                            basis.polynomials().iter().map(|g| g.in_ring(&to)).collect();
                        assert!(
                            from.convert(&to) == Some(groebner_basis(&to, &moved)),
                            "{points:?} modulo {p}: {source:?} to {target:?}"
                        );
                        done += 1;
                    }
                    if cfg!(miri) {
                        return done;
                    }
                }
            }
            done
        }
        let points: Vec<Vec<i64>> = (0..4)
            .map(|_| (0..3).map(|_| random.below(5) as i64 - 2).collect())
            .collect();
        if cfg!(miri) {
            done += ideals::<u64>(&points[..2], &p65521, 1);
            continue;
        }
        done += ideals::<Rational>(&points, &Number::default(), 2);
        done += ideals::<u64>(&points, &p65521, 2);
    }
    assert!(
        done >= if cfg!(miri) { 9 } else { 650 },
        "{done} conversions"
    );
}

#[test]
fn edges() {
    let ring = Ring::<Rational>::new(&["x", "y", "z"], Order::GradedRevLex);
    let p = |s: &str| ring.parse(s).unwrap();
    let lex = ring.with_order(Order::Lex);
    // The whole ring is converted to itself.
    let whole = groebner_basis(&ring, &[p("x*y - 1"), p("x"), p("z")]);
    let got = whole.convert(&lex).unwrap();
    assert!(got.is_whole_ring() && got.ring() == &lex);
    // Ideals with infinitely many zeros have no basis of a finite quotient: Cyclic-4 too.
    assert!(groebner_basis(&ring, &[]).to_lex().is_none());
    assert!(
        groebner_basis(&ring, &[p("x - y"), p("y - z")])
            .to_lex()
            .is_none()
    );
    assert!(
        groebner_basis(&ring, &[p("x*y"), p("z")])
            .convert(&lex)
            .is_none()
    );
    let four = Ring::<Rational>::new(&["a", "b", "c", "d"], Order::GradedRevLex);
    let cyclic: Vec<_> = [
        "a + b + c + d",
        "a*b + b*c + c*d + d*a",
        "a*b*c + b*c*d + c*d*a + d*a*b",
        "a*b*c*d - 1",
    ]
    .iter()
    .map(|s| four.parse(s).unwrap())
    .collect();
    assert!(groebner_basis(&four, &cyclic).to_lex().is_none());
    let modular = Ring::<u64>::modulo(&["a", "b", "c", "d"], Order::GradedRevLex, 65521).unwrap();
    let cyclic: Vec<_> = cyclic
        .iter()
        .map(|g| modular.parse(&g.to_string()).unwrap())
        .collect();
    assert!(groebner_basis(&modular, &cyclic).to_lex().is_none());
    // One point.
    let point = groebner_basis(&ring, &[p("2*x - 1"), p("y + x"), p("z - 3*y")]);
    let text: Vec<String> = point
        .to_lex()
        .unwrap()
        .polynomials()
        .iter()
        .map(|g| g.to_string())
        .collect();
    assert_eq!(text, ["z + 3/2", "y + 1/2", "x - 1/2"]);
    // A basis that is lexicographic already, and the same order again.
    let basis = groebner_basis(
        &lex,
        &[
            lex.parse("x^2 - y").unwrap(),
            lex.parse("y^2 - z").unwrap(),
            lex.parse("z^2 - 2").unwrap(),
        ],
    );
    assert!(basis.to_lex().unwrap() == basis);
    assert!(basis.convert(&lex).unwrap() == basis);
    // The variables in another sequence: z is the greatest, x the least.
    let turned = Ring::<Rational>::new(&["z", "y", "x"], Order::Lex);
    let got = basis.convert(&turned).unwrap();
    let text: Vec<String> = got.polynomials().iter().map(|g| g.to_string()).collect();
    assert_eq!(text, ["x^8 - 2", "y - x^2", "z - x^4"]);
    let want = groebner_basis(
        &turned,
        &[
            turned.parse("x^2 - y").unwrap(),
            turned.parse("y^2 - z").unwrap(),
            turned.parse("z^2 - 2").unwrap(),
        ],
    );
    assert!(got == want);
    assert!(got.convert(&lex).unwrap() == basis);
    // One variable; and no change of anything but the coefficients' field.
    let one = Ring::<u64>::modulo(&["t"], Order::GradedLex, 7).unwrap();
    let basis = groebner_basis(&one, &[one.parse("3*t^3 - t + 1").unwrap()]);
    let text = basis.to_lex().unwrap().polynomials()[0].to_string();
    assert_eq!(text, "t^3 + 2*t + 5");
    // A large quotient in one direction: x^40 = 2, y = x^3 + 1.
    let two = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    let basis = groebner_basis(
        &two,
        &[
            two.parse("x^40 - 2").unwrap(),
            two.parse("y - x^3 - 1").unwrap(),
        ],
    );
    let lex = basis.to_lex().unwrap();
    assert_eq!(lex.len(), 2);
    assert_eq!(lex.polynomials()[0].total_degree(), Some(40));
    assert!(lex.is_shape_position());
    let direct = groebner_basis(
        lex.ring(),
        &[
            lex.ring().parse("x^40 - 2").unwrap(),
            lex.ring().parse("y - x^3 - 1").unwrap(),
        ],
    );
    assert!(lex == direct);
}

#[test]
fn unlucky_and_small_primes_are_passed_over() {
    // Modulo 3, 5 and 7 the ideal of x − 105·y and y² − 2 has the standard monomials 1 and y
    // for y > x, not 1 and x: the three agree, their joined basis is lifted and fails its
    // proof, and the first prime of another shape takes over.
    let ring = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    let gens = [
        ring.parse("x - 105*y").unwrap(),
        ring.parse("y^2 - 2").unwrap(),
    ];
    let basis = groebner_basis(&ring, &gens);
    let turned = Ring::<Rational>::new(&["y", "x"], Order::Lex);
    let want = groebner_basis(
        &turned,
        &[
            turned.parse("x - 105*y").unwrap(),
            turned.parse("y^2 - 2").unwrap(),
        ],
    );
    let text: Vec<String> = want.polynomials().iter().map(|g| g.to_string()).collect();
    assert_eq!(text, ["x^2 - 22050", "y - 1/105*x"]);
    let lists: [&[u64]; 4] = [&[3, 5, 7], &[3], &[7, 3], &[2, 3, 5, 7, 11, 13]];
    for primes in &lists[..if cfg!(miri) { 1 } else { 4 }] {
        let got = fglm_testing::with_first_primes(primes, || basis.convert(&turned));
        assert!(got.as_ref() == Some(&want), "{primes:?}");
        // Back: the primes divide a denominator of the basis.
        let back = fglm_testing::with_first_primes(primes, || want.convert(&ring));
        assert!(back.as_ref() == Some(&basis), "{primes:?}");
    }
    if cfg!(miri) {
        return;
    }
    // Every pair of orders with the small primes first.
    let small = [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31];
    let systems: [(&[&str], &[&str]); 4] = [
        (
            &["x", "y"],
            &["x^2 + 3*x*y - y^2 - 7", "2*x^2 - x*y + 5*y^2 - 3*x - 11"],
        ),
        (&["x", "y", "z"], &["x^2", "x*y", "y^2", "z^3 - z"]),
        (
            &["x", "y", "z"],
            &["x^2 + y + z - 1", "x + y^2 + z - 1", "x + y + z^2 - 1"],
        ),
        (
            &["a", "b", "c"],
            &["c*c+b*b+a*a+b*b+c*c-a", "b*c+a*b+b*a+c*b-b", "c+b+a+b+c-1"],
        ),
    ];
    for (names, gens) in systems {
        let all = orders(names.len());
        let done = fglm_testing::with_first_primes(&small, || {
            all_pairs::<Rational>(names, gens, &Number::default(), &all, &all)
        });
        assert_eq!(done, 25);
    }
}

#[test]
#[should_panic(expected = "the rings have not the same variables")]
fn other_variables_are_refused() {
    let ring = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    let basis = groebner_basis(
        &ring,
        &[ring.parse("x^2 - y").unwrap(), ring.parse("y^2").unwrap()],
    );
    let _ = basis.convert(&Ring::<Rational>::new(&["x", "z"], Order::Lex));
}

#[test]
#[should_panic(expected = "the rings have not the same variables and coefficients")]
fn another_field_is_refused() {
    let ring = Ring::<u64>::modulo(&["x", "y"], Order::GradedRevLex, 7).unwrap();
    let basis = groebner_basis(
        &ring,
        &[ring.parse("x^2 - y").unwrap(), ring.parse("y^2").unwrap()],
    );
    let _ = basis.convert(&Ring::<u64>::modulo(&["x", "y"], Order::Lex, 11).unwrap());
}
