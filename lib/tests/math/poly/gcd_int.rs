//! Greatest common divisors, least common multiples, resultants and discriminants over the
//! integers and the rationals, and over the floats: against the gcd modulo a prime by the core's
//! division (whose degree the gcd over the integers must have for a prime that divides neither
//! leading coefficient), exact division, the Sylvester determinant by Bareiss's elimination, and
//! the products over known roots.

use super::common::*;
use a::math::complex::Complex;
use a::math::numbers::Number;
use a::math::poly::{ModPolynomial, Polynomial};
use a::math::rational::Rational;

/// The prime 2^61 - 1.
fn prime() -> Number {
    Number::from((1u64 << 61) - 1)
}

/// The degree of the monic gcd modulo `p` by Euclid's algorithm on the core's division.
fn degree_mod(a: &Polynomial<Number>, b: &Polynomial<Number>, p: &Number) -> Option<usize> {
    let (mut x, mut y) = (
        ModPolynomial::from_polynomial(a, p),
        ModPolynomial::from_polynomial(b, p),
    );
    while !y.is_zero() {
        let r = x.div_rem(&y).1;
        x = y;
        y = r;
    }
    x.degree()
}

/// Checks `g = gcd(a, b)`: positive leading coefficient, divides both, the content right, and its
/// degree that of the gcd modulo a prime dividing neither leading coefficient.
fn check_gcd(a: &Polynomial<Number>, b: &Polynomial<Number>, g: &Polynomial<Number>) {
    if a.is_zero() && b.is_zero() {
        assert!(g.is_zero());
        return;
    }
    assert!(
        !g.leading().unwrap().is_negative(),
        "sign of gcd({a}, {b}) = {g}"
    );
    assert!(a.div_exact(g).is_some(), "{g} divides {a}");
    assert!(b.div_exact(g).is_some(), "{g} divides {b}");
    assert_eq!(g.content(), a.content().gcd(&b.content()), "content");
    let p = prime();
    if a.is_zero() || b.is_zero() {
        let n = if a.is_zero() { b } else { a };
        assert_eq!(g.degree(), n.degree());
        return;
    }
    let lc = a.leading().unwrap() * b.leading().unwrap();
    if !lc.rem_euclid(&p).is_zero() {
        assert_eq!(g.degree(), degree_mod(a, b, &p), "degree of gcd({a}, {b})");
    }
}

/// The Sylvester determinant of `a` and `b` by Bareiss's fraction-free elimination.
fn sylvester(a: &Polynomial<Number>, b: &Polynomial<Number>) -> Number {
    let (Some(m), Some(n)) = (a.degree(), b.degree()) else {
        return Number::from(0);
    };
    if m + n == 0 {
        return Number::from(1);
    }
    let size = m + n;
    let mut mat = vec![vec![Number::from(0); size]; size];
    for i in 0..n {
        for (j, c) in a.coeffs().iter().rev().enumerate() {
            mat[i][i + j] = c.clone();
        }
    }
    for i in 0..m {
        for (j, c) in b.coeffs().iter().rev().enumerate() {
            mat[n + i][i + j] = c.clone();
        }
    }
    let mut sign = false;
    let mut prev = Number::from(1);
    for k in 0..size {
        let Some(piv) = (k..size).find(|&r| !mat[r][k].is_zero()) else {
            return Number::from(0);
        };
        if piv != k {
            mat.swap(piv, k);
            sign = !sign;
        }
        for i in k + 1..size {
            for j in k + 1..size {
                let t = &(&mat[i][j] * &mat[k][k]) - &(&mat[i][k] * &mat[k][j]);
                mat[i][j] = t.div_exact(&prev);
            }
            mat[i][k] = Number::from(0);
        }
        prev = mat[k][k].clone();
    }
    let d = mat[size - 1][size - 1].clone();
    if sign { -d } else { d }
}

#[test]
fn gcd_edge_cases() {
    let z = Polynomial::<Number>::zero();
    assert_eq!(z.gcd(&z), z);
    assert_eq!(ints(&[-4, -6]).gcd(&z), ints(&[4, 6]));
    assert_eq!(z.gcd(&ints(&[-4, -6])), ints(&[4, 6]));
    assert_eq!(ints(&[6]).gcd(&ints(&[4, 8])), ints(&[2]));
    assert_eq!(ints(&[1, 2, 1]).gcd(&ints(&[-1, -1])), ints(&[1, 1]));
    assert_eq!(ints(&[-12, -6, 6]).gcd(&ints(&[4, 4])), ints(&[2, 2]));
    // Coprime.
    assert_eq!(ints(&[1, 0, 1]).gcd(&ints(&[1, 1])), ints(&[1]));
    // Equal up to the content and the sign.
    let a = ints(&[3, -5, 0, 7, 2]);
    assert_eq!(
        (&a * &ints(&[-3])).gcd(&(&a * &ints(&[6]))),
        &a * &ints(&[3])
    );
    assert_eq!(z.lcm(&a), z);
    assert_eq!(ints(&[2, 2]).lcm(&ints(&[-3, 0, 3])), ints(&[-6, 0, 6]));
}

#[test]
fn gcd_of_random_polynomials() {
    let mut st = 0xC0FF_EE12_3456_789A;
    for _ in 0..size(120, 6) {
        let g = poly(&mut st, size(7, 4), size(12, 4));
        let a = &poly(&mut st, size(9, 5), size(12, 4)) * &g;
        let b = &poly(&mut st, size(9, 5), size(12, 4)) * &g;
        let h = a.gcd(&b);
        check_gcd(&a, &b, &h);
        assert_eq!(b.gcd(&a), h);
        // gcd · lcm = |a b| up to the sign of the leading coefficient.
        if !a.is_zero() && !b.is_zero() {
            let l = a.lcm(&b);
            assert!(!l.leading().unwrap().is_negative());
            let ab = &a * &b;
            let gl = &h * &l;
            assert!(gl == ab || gl == -&ab, "gcd·lcm of {a}, {b}");
        }
    }
}

#[test]
fn gcd_of_large_coefficients_and_degrees() {
    // Short polynomials of long coefficients take the heuristic gcd; long ones the multimodular
    // algorithm; both with a common factor and without.
    let mut st = 0x1357_9BDF_2468_ACE0;
    let cases: &[(usize, usize)] = if cfg!(miri) {
        &[(4, 40), (12, 9)]
    } else {
        &[(4, 400), (12, 150), (40, 40), (300, 8), (900, 9)]
    };
    for &(len, bytes) in cases {
        for _ in 0..size(2, 1) {
            let lg = 1 + below(&mut st, len as u64 / 2 + 1) as usize;
            let g = Polynomial::new(coeffs(&mut st, lg, bytes));
            let a = &Polynomial::new(coeffs(&mut st, len, bytes)) * &g;
            let b = &Polynomial::new(coeffs(&mut st, len - 1, bytes)) * &g;
            let h = a.gcd(&b);
            check_gcd(&a, &b, &h);
            let c = Polynomial::new(coeffs(&mut st, len, bytes));
            let d = Polynomial::new(coeffs(&mut st, len + 1, bytes));
            check_gcd(&c, &d, &c.gcd(&d));
        }
    }
}

#[test]
fn gcd_with_many_primes() {
    if cfg!(miri) {
        return;
    }
    // A gcd with coefficients of several words, which the images modulo primes below 2^63 need
    // several primes for, and leading coefficients that share factors.
    let mut st = 0xFEED_FACE_CAFE_BEEF;
    for _ in 0..size(3, 1) {
        let g = Polynomial::new(coeffs(&mut st, 30, 40));
        let mut u = Polynomial::new(coeffs(&mut st, 200, 2));
        let mut v = Polynomial::new(coeffs(&mut st, 199, 2));
        u = &u * &ints(&[6]);
        v = &v * &ints(&[10]);
        let (a, b) = (&g * &u, &g * &v);
        let h = a.gcd(&b);
        check_gcd(&a, &b, &h);
    }
}

#[test]
fn resultants_agree_with_sylvester() {
    let mut st = 0x0BAD_5EED_1234_5678;
    for _ in 0..size(60, 4) {
        let a = poly(&mut st, size(7, 5), size(6, 3));
        let b = poly(&mut st, size(7, 5), size(6, 3));
        assert_eq!(a.resultant(&b), sylvester(&a, &b), "res({a}, {b})");
    }
    assert_eq!(ints(&[2]).resultant(&ints(&[3])), Number::from(1));
    assert_eq!(ints(&[2]).resultant(&ints(&[1, 0, 1])), Number::from(4));
    assert_eq!(ints(&[1, 0, 1]).resultant(&ints(&[2])), Number::from(4));
    assert_eq!(
        Polynomial::<Number>::zero().resultant(&ints(&[1, 1])),
        Number::from(0)
    );
}

#[test]
fn resultants_over_known_roots() {
    // res(Π (x - rᵢ), b) = Π b(rᵢ), and disc(Π (x - rᵢ)) = Π_{i<j} (rᵢ - rⱼ)².
    let mut st = 0x7357_1357_2468_0000;
    for _ in 0..size(6, 1) {
        let k = 2 + below(&mut st, size(30, 4) as u64) as usize;
        let roots: Vec<i64> = (0..k).map(|_| below(&mut st, 2001) as i64 - 1000).collect();
        let mut f = ints(&[1]);
        for &r in &roots {
            f = &f * &ints(&[-r, 1]);
        }
        let lb = 1 + below(&mut st, size(40, 5) as u64) as usize;
        let b = Polynomial::new(coeffs(&mut st, lb, size(20, 4)));
        let mut want = Number::from(1);
        for &r in &roots {
            want = &want * &b.eval(&Number::from(r));
        }
        if b.is_zero() {
            want = Number::from(0);
        }
        assert_eq!(f.resultant(&b), want);
        let mut disc = Number::from(1);
        for i in 0..k {
            for j in i + 1..k {
                let d = Number::from(roots[i] - roots[j]);
                disc = &disc * &(&d * &d);
            }
        }
        assert_eq!(f.discriminant(), disc);
        // res(a, b) = (-1)^(deg a deg b) res(b, a).
        if let (Some(da), Some(db)) = (f.degree(), b.degree()) {
            let r = b.resultant(&f);
            let flip = if da * db % 2 == 1 { -r } else { r };
            assert_eq!(f.resultant(&b), flip);
        }
    }
}

#[test]
fn resultant_multiplicativity_at_size() {
    if cfg!(miri) {
        return;
    }
    let mut st = 0x1111_2222_3333_4444;
    for _ in 0..size(2, 1) {
        let a = Polynomial::new(coeffs(&mut st, 60, 12));
        let b = Polynomial::new(coeffs(&mut st, 40, 12));
        let c = Polynomial::new(coeffs(&mut st, 30, 12));
        assert_eq!(a.resultant(&(&b * &c)), &a.resultant(&b) * &a.resultant(&c));
        assert!((&a * &c).resultant(&(&b * &c)).is_zero());
    }
}

#[test]
fn discriminant_edge_cases() {
    assert_eq!(Polynomial::<Number>::zero().discriminant(), Number::from(0));
    assert_eq!(ints(&[5]).discriminant(), Number::from(0));
    assert_eq!(ints(&[1, 2]).discriminant(), Number::from(1));
    assert_eq!(ints(&[1, 0, 0, 3]).discriminant(), Number::from(-243));
    assert_eq!(ints(&[2, 3, 1]).discriminant(), Number::from(1));
}

#[test]
fn rational_gcd_resultant_and_xgcd() {
    let mut st = 0x2222_7777_ABCD_0001;
    for _ in 0..size(30, 3) {
        let g = rpoly(&mut st, size(5, 3), size(4, 2));
        let a = &rpoly(&mut st, size(6, 3), size(4, 2)) * &g;
        let b = &rpoly(&mut st, size(6, 3), size(4, 2)) * &g;
        let h = a.gcd(&b);
        // That of the primitive parts, monic.
        let (_, pa) = a.to_primitive();
        let (_, pb) = b.to_primitive();
        let want: Polynomial<Rational> = pa.gcd(&pb).into();
        assert_eq!(h, want.to_monic());
        let (h2, s, t) = a.xgcd(&b);
        assert_eq!(h2, h);
        assert_eq!(&(&s * &a) + &(&t * &b), h);
        // The resultant: the Sylvester determinant of the integer multiples.
        let (ca, qa) = a.to_primitive();
        let (cb, qb) = b.to_primitive();
        if let (Some(da), Some(db)) = (qa.degree(), qb.degree()) {
            let want =
                &(&Rational::from(sylvester(&qa, &qb)) * &ca.pow(db as i32)) * &cb.pow(da as i32);
            assert_eq!(a.resultant(&b), want);
        } else {
            assert!(
                a.resultant(&b).is_zero()
                    || a.is_zero()
                    || b.is_zero()
                    || a.degree() == Some(0)
                    || b.degree() == Some(0)
            );
        }
        let l = a.lcm(&b);
        if !a.is_zero() && !b.is_zero() {
            assert!((&l % &a).is_zero() && (&l % &b).is_zero() && l.is_monic());
        }
    }
    // disc(x² - 1/4) = 1
    let f = Polynomial::new(vec![
        Rational::new((-1).into(), 4.into()),
        0.into(),
        1.into(),
    ]);
    assert_eq!(f.discriminant(), Rational::from(1));
}

#[test]
fn float_gcd_resultant_and_discriminant() {
    // (x - 1)(x - 2) and (x - 1)(x - 3): exact in binary.
    let a = Polynomial::new(vec![2.0, -3.0, 1.0]);
    let b = Polynomial::new(vec![3.0, -4.0, 1.0]);
    assert_eq!(a.gcd(&b).coeffs(), [-1.0, 1.0]);
    let (g, s, t) = a.xgcd(&b);
    assert_eq!(g.coeffs(), [-1.0, 1.0]);
    assert_eq!((&(&s * &a) + &(&t * &b)).coeffs(), [-1.0, 1.0]);
    // res((x-1)(x-2), x - 4) = (4-1)(4-2) = 6; disc(x² - 3x + 2) = 1.
    assert_eq!(a.resultant(&Polynomial::new(vec![-4.0, 1.0])), 6.0);
    assert_eq!(a.discriminant(), 1.0);
    assert_eq!(a.lcm(&b).coeffs(), [-6.0, 11.0, -6.0, 1.0]);
    // Complex: (x - i)(x + i) = x² + 1 and x - i.
    let c = |re: f64, im: f64| Complex::new(re, im);
    let p = Polynomial::new(vec![c(1.0, 0.0), c(0.0, 0.0), c(1.0, 0.0)]);
    let q = Polynomial::new(vec![c(0.0, -1.0), c(1.0, 0.0)]);
    assert_eq!(p.gcd(&q), q);
    assert_eq!(p.resultant(&q), c(0.0, 0.0));
    assert_eq!(p.discriminant(), c(-4.0, 0.0));
}

/// The subresultant of index `j` of `p` and `q` (degrees `m ≥ n > j`) by its definition: the
/// determinants, by Bareiss's elimination, of the rows `x^(n-j-1)p … p, x^(m-j-1)q … q` cut to the
/// top `m + n - 2j - 1` columns and the column of `xⁱ`.
fn subresultant(p: &Polynomial<Number>, q: &Polynomial<Number>, j: usize) -> Polynomial<Number> {
    let (m, n) = (p.degree().unwrap(), q.degree().unwrap());
    let rows = m + n - 2 * j;
    let width = m + n - j;
    // Row r as coefficients of x^(width-1) down to x^0.
    let mut base: Vec<Vec<Number>> = Vec::new();
    for k in (0..n - j).rev() {
        let mut row = vec![Number::from(0); width];
        for (i, c) in p.coeffs().iter().enumerate() {
            row[width - 1 - (i + k)] = c.clone();
        }
        base.push(row);
    }
    for k in (0..m - j).rev() {
        let mut row = vec![Number::from(0); width];
        for (i, c) in q.coeffs().iter().enumerate() {
            row[width - 1 - (i + k)] = c.clone();
        }
        base.push(row);
    }
    let mut out = Vec::new();
    for i in 0..=j {
        let cols: Vec<usize> = (0..rows - 1).chain([width - 1 - i]).collect();
        let mat: Vec<Vec<Number>> = base
            .iter()
            .map(|r| cols.iter().map(|&c| r[c].clone()).collect())
            .collect();
        out.push(det(mat));
    }
    Polynomial::new(out)
}

/// The determinant by Bareiss's elimination.
fn det(mut mat: Vec<Vec<Number>>) -> Number {
    let size = mat.len();
    let mut sign = false;
    let mut prev = Number::from(1);
    for k in 0..size {
        let Some(piv) = (k..size).find(|&r| !mat[r][k].is_zero()) else {
            return Number::from(0);
        };
        if piv != k {
            mat.swap(piv, k);
            sign = !sign;
        }
        for i in k + 1..size {
            for j in k + 1..size {
                let t = &(&mat[i][j] * &mat[k][k]) - &(&mat[i][k] * &mat[k][j]);
                mat[i][j] = t.div_exact(&prev);
            }
            mat[i][k] = Number::from(0);
        }
        prev = mat[k][k].clone();
    }
    let d = mat[size - 1][size - 1].clone();
    if sign { -d } else { d }
}

#[test]
fn subresultants_agree_with_their_definition() {
    let mut st = 0x5AB5_E5D1_7EAD_0042;
    for _ in 0..size(40, 3) {
        let m = 1 + below(&mut st, size(7, 4) as u64) as usize;
        let n = 1 + below(&mut st, m as u64) as usize;
        let mut p = Polynomial::new(coeffs(&mut st, m + 1, 3));
        let mut q = Polynomial::new(coeffs(&mut st, n + 1, 3));
        // Defective sequences: a common factor, or sparse inputs.
        if below(&mut st, 3) == 0 && n >= 2 {
            let g = Polynomial::new(coeffs(&mut st, 2, 2));
            p = &p.truncate(m) * &g;
            q = &q.truncate(n) * &g;
        }
        if below(&mut st, 3) == 0 {
            p = p.map(|c| {
                if c.bits() % 2 == 0 {
                    Number::from(0)
                } else {
                    c.clone()
                }
            });
        }
        let (Some(dm), Some(dn)) = (p.degree(), q.degree()) else {
            continue;
        };
        if dn == 0 || dm < dn {
            continue;
        }
        let s = p.subresultants(&q);
        let want: Vec<Polynomial<Number>> = (0..dn)
            .map(|j| subresultant(&p, &q, j))
            .filter(|s| !s.is_zero())
            .collect();
        assert_eq!(s, want, "subresultants of {p} and {q}");
        if let Some(s0) = s.first()
            && s0.degree() == Some(0)
        {
            assert_eq!(s0.coeffs()[0], p.resultant(&q));
        }
    }
}

/// The oracle's extended gcd over the rationals: Euclid's algorithm on the core's division.
fn euclid_xgcd(
    a: &Polynomial<Rational>,
    b: &Polynomial<Rational>,
) -> (
    Polynomial<Rational>,
    Polynomial<Rational>,
    Polynomial<Rational>,
) {
    let (mut r0, mut r1) = (a.clone(), b.clone());
    let (mut s0, mut s1) = (Polynomial::one(), Polynomial::zero());
    let (mut t0, mut t1) = (Polynomial::zero(), Polynomial::one());
    while !r1.is_zero() {
        let (q, r) = r0.div_rem(&r1);
        let s = &s0 - &(&q * &s1);
        let t = &t0 - &(&q * &t1);
        (r0, r1) = (r1, r);
        (s0, s1) = (s1, s);
        (t0, t1) = (t1, t);
    }
    match r0.leading().cloned() {
        None => (r0, Polynomial::zero(), Polynomial::zero()),
        Some(l) => {
            let inv = l.recip();
            (r0.scale(&inv), s0.scale(&inv), t0.scale(&inv))
        }
    }
}

#[test]
fn rational_xgcd_agrees_with_euclid() {
    // The multimodular cofactors are the unique ones of the least degrees, Euclid's.
    let mut st = 0x4242_1717_9090_3131;
    for _ in 0..size(25, 2) {
        let lg = below(&mut st, size(6, 3) as u64) as usize;
        let g = Polynomial::new(rats_of(&mut st, lg));
        let la = below(&mut st, size(20, 4) as u64) as usize;
        let lb = below(&mut st, size(20, 4) as u64) as usize;
        let a = &Polynomial::new(rats_of(&mut st, la)) * &g;
        let b = &Polynomial::new(rats_of(&mut st, lb)) * &g;
        assert_eq!(a.xgcd(&b), euclid_xgcd(&a, &b), "xgcd of {a} and {b}");
    }
}

/// `len` random rationals of short numerators and denominators.
fn rats_of(st: &mut u64, len: usize) -> Vec<Rational> {
    (0..len).map(|_| rational(st, 3)).collect()
}

#[test]
fn subresultants_across_long_gaps() {
    // q of degree 6 and p = (x + 2)q + r with r of degree 2, 1 or 0: the first step falls 4, 5
    // or 6 degrees, and Lazard's powering takes its multiplying steps (δ - 1 = 3, 4, 5).
    let q = ints(&[1, 3, 0, -2, 0, 0, 1]);
    for r in [ints(&[7, 2, 5]), ints(&[4, -3]), ints(&[9])] {
        let p = &(&ints(&[2, 1]) * &q) + &r;
        let want: Vec<Polynomial<Number>> = (0..6)
            .map(|j| subresultant(&p, &q, j))
            .filter(|s| !s.is_zero())
            .collect();
        assert_eq!(p.subresultants(&q), want);
        // With a content in the gap's leading coefficient.
        let q3 = &q * &ints(&[3]);
        let p3 = &(&ints(&[2, 1]) * &q3) + &(&r * &ints(&[5]));
        let want: Vec<Polynomial<Number>> = (0..6)
            .map(|j| subresultant(&p3, &q3, j))
            .filter(|s| !s.is_zero())
            .collect();
        assert_eq!(p3.subresultants(&q3), want);
    }
}

#[test]
fn many_primes_for_long_coefficients() {
    // Regression: the primes past the first window of the sieve (about 760 below 2^62; a dozen
    // under Miri). Coefficients of 1000 bits at degrees 5 to 30 need up to a thousand primes for
    // the resultant: against the Sylvester determinant and the subresultant chain's S₀; the gcd
    // and the rational xgcd of such polynomials too.
    let mut st = 0x1000_B175_DEAD_0005;
    let (bytes, degrees): (usize, &[usize]) = if cfg!(miri) {
        (12, &[3, 5])
    } else {
        (125, &[5, 10, 30])
    };
    for &d in degrees {
        let a = Polynomial::new(coeffs(&mut st, d + 1, bytes));
        let b = Polynomial::new(coeffs(&mut st, d, bytes));
        let r = a.resultant(&b);
        if d <= 10 {
            assert_eq!(r, sylvester(&a, &b), "res at degree {d}");
        }
        let s0 = a.subresultants(&b);
        let want = match s0.first() {
            Some(s) if s.degree() == Some(0) => s.coeffs()[0].clone(),
            _ => Number::from(0),
        };
        assert_eq!(r, want, "res against the chain at degree {d}");
        let g = Polynomial::new(coeffs(&mut st, d / 2 + 1, bytes));
        let (ga, gb) = (&a * &g, &b * &g);
        check_gcd(&ga, &gb, &ga.gcd(&gb));
        let qa: Polynomial<Rational> = (&ga).into();
        let qb: Polynomial<Rational> = (&gb).into();
        let (h, s, t) = qa.xgcd(&qb);
        assert_eq!(&(&s * &qa) + &(&t * &qb), h);
        assert_eq!(h, qa.gcd(&qb));
    }
}

/// A random integer of exactly `bits` bits, of either sign.
fn exact(st: &mut u64, bits: u32) -> Number {
    let mut x = Number::from(1u8);
    let mut left = bits - 1;
    while left > 0 {
        let k = left.min(32);
        x = &(&x << (k as usize)) + &Number::from(xorshift(st) >> (64 - k));
        left -= k;
    }
    if below(st, 2) == 1 { -x } else { x }
}

/// A polynomial of `len` coefficients of exactly `bits` bits.
fn exact_poly(st: &mut u64, len: usize, bits: u32) -> Polynomial<Number> {
    Polynomial::new((0..len).map(|_| exact(st, bits)).collect())
}

#[test]
fn resultants_by_the_chain_and_by_the_primes() {
    // The resultant is the last subresultant for the shortest polynomials and multimodular past
    // a length that grows with the coefficients (2 below 48 bits, 4 below 100, 5 below 200, 6
    // below 450, 7 above): both sides of every boundary against the Sylvester determinant, in
    // both orders, and 0 with a common factor. The primes' residues are joined on words with
    // inverses kept from call to call, so every size is taken twice.
    let mut st = 0x5EED_0F7E_5017_A27C;
    let (sizes, lens): (&[u32], std::ops::RangeInclusive<usize>) = if cfg!(miri) {
        (&[20, 64], 2..=3)
    } else {
        (
            &[20, 47, 48, 64, 99, 100, 130, 199, 200, 300, 449, 450, 520],
            2..=8,
        )
    };
    let c = ints(&[-3, 1]);
    for &bits in sizes {
        for n in lens.clone() {
            for _ in 0..2 {
                let a = exact_poly(&mut st, n + 1, bits);
                let b = exact_poly(&mut st, n, bits);
                let r = a.resultant(&b);
                assert_eq!(r, sylvester(&a, &b), "res at {bits} bits, {n} coefficients");
                let swapped = if n & (n - 1) & 1 == 1 { -&r } else { r.clone() };
                assert_eq!(b.resultant(&a), swapped, "order at {bits} bits, {n}");
                assert!((&a * &c).resultant(&(&b * &c)).is_zero());
            }
        }
    }
}

#[test]
fn gcd_of_short_polynomials_at_every_size() {
    // The heuristic gcd reads its quotients' digits in a base 2^s that follows the coefficients:
    // every size from 40 to 140 bits, so that s passes the multiples of 64, and the lengths on
    // both sides of where the multimodular algorithm takes over (8 coefficients; 5 from 512
    // bits).
    let mut st = 0x0D16_175A_7E4E_2751;
    let sizes: Vec<u32> = if cfg!(miri) {
        vec![40, 64]
    } else {
        (40..=140).chain([255, 256, 257, 500, 520, 1100]).collect()
    };
    let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
        &[(2, 2, 3)]
    } else {
        &[(2, 2, 3), (3, 3, 2), (2, 4, 4), (4, 5, 6), (3, 7, 6)]
    };
    for &bits in &sizes {
        for &(lg, la, lb) in shapes {
            let g = exact_poly(&mut st, lg, bits / 2);
            let a = &exact_poly(&mut st, la, bits - bits / 2) * &g;
            let b = &exact_poly(&mut st, lb, bits - bits / 2) * &g;
            let h = a.gcd(&b);
            check_gcd(&a, &b, &h);
            assert_eq!(b.gcd(&a), h, "order at {bits} bits");
            assert!(h.degree() >= g.degree());
        }
    }
}

#[test]
fn rational_gcd_over_mixed_denominators() {
    // Coefficients in words with denominators that differ (the primitive part on words), and
    // with a long one among them (on numbers): the primitive part, the gcd and the cofactors
    // against Euclid's algorithm on the core's division.
    let mut st = 0x0DE7_0417_A702_5EED;
    let word = |st: &mut u64| {
        let num = Number::from(below(st, 2000)) - Number::from(1000u32);
        Rational::new(num, Number::from(1 + below(st, 40)))
    };
    for round in 0..size(40, 3) {
        let long = round % 3 == 2;
        let mut make = |len: usize| -> Polynomial<Rational> {
            let mut c: Vec<Rational> = (0..len).map(|_| word(&mut st)).collect();
            if long {
                let at = below(&mut st, len as u64) as usize;
                c[at] = rational(&mut st, 14);
            }
            while c.last().is_some_and(Rational::is_zero) {
                *c.last_mut().unwrap() = word(&mut st);
            }
            Polynomial::new(c)
        };
        let g = make(1 + round % 4);
        let a = &make(2 + round % 5) * &g;
        let b = &make(1 + round % 6) * &g;
        for p in [&a, &b] {
            let (c, q) = p.to_primitive();
            assert_eq!(q.content(), Number::from(1));
            assert!(!q.leading().unwrap().is_negative());
            let back: Polynomial<Rational> = q.into();
            assert_eq!(&back.scale(&c), p);
        }
        let want = euclid_xgcd(&a, &b);
        assert_eq!(a.gcd(&b), want.0);
        assert_eq!(a.xgcd(&b), want);
    }
}

#[test]
fn resultants_and_gcds_with_gaps_and_a_prime_passed_over() {
    // Quotients of more than two coefficients (a first step across a gap of degrees, and sparse
    // polynomials whose remainders fall by more than one) take the true remainders modulo each
    // prime; and a leading coefficient that the first prime below 2^62 divides (2^62 - 57) makes
    // the algorithms pass that prime over, the residues then joined without the kept inverses.
    let mut st = 0x6A95_0F0D_E67E_E500;
    let top = Number::from((1u64 << 62) - 57);
    let rounds = size(12, 1);
    let bits = if cfg!(miri) { 20 } else { 64 };
    for round in 0..rounds {
        // A gap at the first step.
        let a = exact_poly(&mut st, 10 + round % 3, bits);
        let b = exact_poly(&mut st, 6, bits);
        assert_eq!(a.resultant(&b), sylvester(&a, &b), "gap, round {round}");
        // Sparse: x^9 + c against x^6 + d x + e.
        let mut sa = vec![Number::from(0); 10];
        sa[0] = exact(&mut st, bits);
        sa[9] = exact(&mut st, bits);
        let mut sb = vec![Number::from(0); 7];
        sb[0] = exact(&mut st, bits);
        sb[1] = exact(&mut st, bits);
        sb[6] = exact(&mut st, bits);
        let (sa, sb) = (Polynomial::new(sa), Polynomial::new(sb));
        assert_eq!(
            sa.resultant(&sb),
            sylvester(&sa, &sb),
            "sparse, round {round}"
        );
        // The first prime divides a leading coefficient.
        let mut ca = exact_poly(&mut st, 8, bits).into_coeffs();
        ca[7] = &top * &Number::from(1 + below(&mut st, 5));
        let pa = Polynomial::new(ca);
        let pb = exact_poly(&mut st, 7, bits);
        assert_eq!(
            pa.resultant(&pb),
            sylvester(&pa, &pb),
            "prime, round {round}"
        );
        assert_eq!(
            pb.resultant(&pa),
            sylvester(&pb, &pa),
            "prime, round {round}"
        );
        // The same shapes with a common factor, through the gcd.
        let g = exact_poly(&mut st, 3, bits / 2);
        for (x, y) in [(&a, &b), (&sa, &sb), (&pa, &pb)] {
            let (x, y) = (x * &g, y * &g);
            let h = x.gcd(&y);
            check_gcd(&x, &y, &h);
            assert_eq!(y.gcd(&x), h);
        }
        // A long polynomial against a short one: a gap inside the gcd's own steps.
        let (x, y) = (
            &exact_poly(&mut st, 10, bits) * &g,
            &exact_poly(&mut st, 2, bits) * &g,
        );
        check_gcd(&x, &y, &x.gcd(&y));
        check_gcd(&pa, &pb, &pa.gcd(&pb));
    }
}

#[test]
fn rational_gcd_and_cofactors_over_a_long_denominator() {
    // A gcd of many coefficients with a long leading one, and cofactors over a long resultant:
    // the coefficients are brought to lowest terms by the part of the denominator that can
    // cancel. Random coefficients (the part is a few small primes), powers of primes shared
    // with the denominator, a part longer than a word (a power of two beyond 64 bits), a
    // coefficient that the denominator divides and one that is zero: against Euclid's algorithm.
    let mut st = 0x10C6_DE40_0F1A_7E55;
    for round in 0..size(8, 4) {
        let len = 10 + round % 5;
        let mut g: Vec<Number> = exact_poly(&mut st, len, 300).into_coeffs();
        let lead = g[len - 1].clone();
        match round % 4 {
            1 => {
                let f = Number::from(3u32.pow(5) * 5 * 7);
                g[len - 1] = &lead * &f;
                g[1] = &g[1] * &Number::from(9u32);
                g[2] = &g[2] * &Number::from(3u32 * 7 * 7);
                g[4] = &g[4] * &f;
            }
            2 => {
                g[len - 1] = &lead << 70;
                g[0] = &g[0] << 3;
                g[3] = &g[3] << 90;
            }
            3 => {
                g[5] = &lead * &Number::from(below(&mut st, 1000) + 2);
                g[2] = Number::from(0u32);
            }
            _ => {}
        }
        if round % 2 == 1 {
            g[len - 1] = -g[len - 1].clone();
        }
        let g: Polynomial<Rational> = Polynomial::new(g).into();
        let u: Polynomial<Rational> = exact_poly(&mut st, 10, 40).into();
        let v: Polynomial<Rational> = exact_poly(&mut st, 9, 40).into();
        let (a, b) = (&u * &g, &v * &g);
        let want = euclid_xgcd(&a, &b);
        assert_eq!(a.gcd(&b), want.0, "round {round}");
        assert_eq!(a.xgcd(&b), want, "round {round}");
        let (d, s, t) = a.xgcd(&b);
        assert_eq!(&(&s * &a) + &(&t * &b), d);
    }
}

#[test]
fn resultants_by_the_regular_chain_on_limbs() {
    // The chain on limbs takes the resultants of short polynomials whose remainders fall one
    // degree a step: at every size, of equal degrees and of degrees one apart, in both orders,
    // with factors that are even (the exact divisions take the power of two out, of more than a
    // limb too), with a common factor (a zero resultant) and with gaps (left to the chain on
    // numbers): against the determinant of Sylvester's matrix.
    let mut st = 0x5B8E_5017_A4C4_A111;
    for round in 0..size(60, 6) {
        let bits = [8u32, 30, 64, 65, 130, 300, 700][round % 7];
        let lq = 2 + round % 6;
        let lp = lq + round / 7 % 2;
        let mut p = exact_poly(&mut st, lp, bits);
        let mut q = exact_poly(&mut st, lq, bits);
        match round % 5 {
            1 => {
                // Even everywhere.
                p = p.scale(&Number::from(12u32));
                q = q.scale(&Number::from(1u64 << 40));
            }
            2 => {
                let by = Number::from(1u32) << 70;
                q = q.scale(&by);
            }
            3 if lq >= 3 => {
                // A common factor.
                let f = exact_poly(&mut st, 2, bits);
                p = &p * &f;
                q = &q * &f;
            }
            4 if lq >= 4 => {
                // A gap: the second coefficient from the top of the divisor's remainder falls.
                let mut c = q.into_coeffs();
                let n = c.len();
                c[n - 2] = Number::from(0u32);
                c[n - 3] = Number::from(0u32);
                q = Polynomial::new(c);
                let mut c = p.into_coeffs();
                let n = c.len();
                c[n - 2] = Number::from(0u32);
                p = Polynomial::new(c);
            }
            _ => {}
        }
        if p.length() > 8 || q.length() > 8 {
            continue;
        }
        let want = sylvester(&p, &q);
        assert_eq!(p.resultant(&q), want, "round {round}");
        let (dp, dq) = (p.length() - 1, q.length() - 1);
        let back = if dp & dq & 1 == 1 {
            -want.clone()
        } else {
            want
        };
        assert_eq!(q.resultant(&p), back, "round {round}");
    }
}

#[test]
fn contents_and_denominators_on_limbs() {
    // Coefficients of two limbs with a content (of a word and of two limbs), a negative leading
    // coefficient and zeros among them: the gcd against its definition. And long numerators over
    // short denominators that differ: the primitive part, the gcd and the cofactors against
    // Euclid's algorithm.
    let mut st = 0xC047_E475_0F2A_11B5;
    for round in 0..size(40, 4) {
        let content = exact(&mut st, [20u32, 40, 70][round % 3]);
        let other = exact(&mut st, 30);
        let g = exact_poly(&mut st, 2 + round % 3, 20);
        let mut u = exact_poly(&mut st, 2 + round % 4, 30).into_coeffs();
        if u.len() > 2 {
            u[1] = Number::from(0u32);
        }
        let u = Polynomial::new(u);
        let v = exact_poly(&mut st, 1 + round % 3, 30);
        let a = (&u * &g).scale(&content);
        let b = (&v * &g).scale(&(&content * &other));
        check_gcd(&a, &b, &a.gcd(&b));
        assert_eq!(a.gcd(&b).content(), a.content().gcd(&b.content()));
        assert_eq!(&a.content() % &content, Number::from(0u32));
    }
    for round in 0..size(30, 3) {
        let mut make = |len: usize| -> Polynomial<Rational> {
            Polynomial::new(
                (0..len)
                    .map(|_| {
                        let den = Number::from(1 + below(&mut st, 1 << 20));
                        Rational::new(exact(&mut st, 100 + 40 * (round % 3) as u32), den)
                    })
                    .collect(),
            )
        };
        let g = make(1 + round % 4);
        let a = &make(2 + round % 4) * &g;
        let b = &make(1 + round % 5) * &g;
        for p in [&a, &g] {
            let (c, q) = p.to_primitive();
            assert_eq!(q.content(), Number::from(1));
            assert!(!q.leading().unwrap().is_negative());
            let back: Polynomial<Rational> = q.into();
            assert_eq!(&back.scale(&c), p);
        }
        let want = euclid_xgcd(&a, &b);
        assert_eq!(a.gcd(&b), want.0, "round {round}");
        assert_eq!(a.xgcd(&b), want, "round {round}");
    }
}

#[test]
fn gcd_of_long_polynomials_by_the_half_gcd_and_the_early_trial() {
    // Past the crossover of the primes' half gcd (3,000 coefficients in the divisor at most),
    // the images are its; and a candidate whose coefficients are well below the modulus is
    // tried before an image confirms it, here after two primes (coefficients of 40 bits) and
    // after several (of 150). The gcd of f·u and f·v for coprime u and v is f, primitive and of
    // a positive leading coefficient.
    let mut st = 0x1A7E_6CD0_0F10_4651;
    for (len, bits) in [(3300usize, 40u32), (3100, 150), (40, 150), (7, 300)] {
        if len > 100 && cfg!(miri) {
            continue;
        }
        let f = exact_poly(&mut st, len / 2, bits);
        let u = exact_poly(&mut st, len - len / 2 + 1, bits);
        let v = exact_poly(&mut st, len - len / 2, bits);
        let (a, b) = (&f * &u, &f * &v);
        let mut want = f.primitive_part();
        if want.leading().unwrap().is_negative() {
            want = -want;
        }
        assert_eq!(a.gcd(&b), want, "len {len} bits {bits}");
        assert_eq!(b.gcd(&a), want, "len {len} bits {bits}");
        // Coprime at that length: one image shows it.
        assert_eq!(u.gcd(&v).degree(), Some(0));
    }
}

#[test]
fn rational_cofactors_from_the_quotients_of_the_gcd() {
    // The cofactors over the rationals are those of the quotients by the gcd, which come with
    // it: read back from the divisions that check the heuristic gcd's candidate (up to 8
    // coefficients) and the multimodular one's (longer). Against Euclid's algorithm, at every
    // pair of lengths on both sides of that, the shorter polynomial first and second, negative
    // leading coefficients, coprime pairs, a gcd that is one of the two and equal polynomials,
    // short and long coefficients, over denominators of a word and longer.
    let mut st = 0xC0FA_C702_5EED_1234;
    let rat = |p: Polynomial<Number>, d: &Number| -> Polynomial<Rational> {
        Polynomial::new(
            p.into_coeffs()
                .into_iter()
                .map(|x| Rational::new(x, d.clone()))
                .collect::<Vec<_>>(),
        )
    };
    for bits in [20u32, 60, 150] {
        for (lu, lv, lg) in [
            (2usize, 2usize, 2usize),
            (4, 3, 3),
            (3, 4, 3),
            (1, 4, 3),
            (4, 1, 4),
            (5, 5, 1),
            (6, 5, 6),
            (5, 7, 9),
            (9, 3, 12),
            (12, 11, 2),
        ] {
            for round in 0..size(3, 1) {
                let g = exact_poly(&mut st, lg, bits);
                let mut u = exact_poly(&mut st, lu, bits);
                let v = exact_poly(&mut st, lv, bits);
                if round == 1 {
                    u = -u;
                }
                let (da, db) = (exact(&mut st, bits).abs(), exact(&mut st, 30).abs());
                let (a, b) = (rat(&u * &g, &da), rat(&v * &g, &db));
                let want = euclid_xgcd(&a, &b);
                let got = a.xgcd(&b);
                assert_eq!(
                    got, want,
                    "bits {bits} lengths {lu} {lv} {lg} round {round}"
                );
                let (d, s, t) = got;
                assert_eq!(&(&s * &a) + &(&t * &b), d);
                assert_eq!(a.gcd(&b), d);
                // The same polynomial twice, and one a multiple of the other by a constant.
                let (d, s, t) = a.xgcd(&a);
                assert_eq!(&(&s * &a) + &(&t * &a), d);
                let c = a.scale(&Rational::new(Number::from(-7), Number::from(3)));
                let (d, s, t) = a.xgcd(&c);
                assert_eq!(&(&s * &a) + &(&t * &c), d);
                assert_eq!(d, a.gcd(&c));
            }
        }
    }
}

#[test]
fn gcd_of_polynomials_that_are_not_primitive() {
    // The gcd is found on the polynomials as they are when all their coefficients share no
    // factor, and over the rationals without a look at the contents: a content in one only, in
    // the other only, a short one and a long one shared (which the leading coefficients' gcd
    // gives away, and is taken out first), and a common factor of a long leading coefficient
    // with none. At lengths on both sides of the heuristic gcd's, short and long coefficients,
    // with a common factor and coprime, and for a polynomial against a multiple of itself.
    let mut st = 0x5EED_C0A7_E175_0001;
    let rat = |p: &Polynomial<Number>, d: &Number| -> Polynomial<Rational> {
        Polynomial::new(
            p.coeffs()
                .iter()
                .map(|x| Rational::new(x.clone(), d.clone()))
                .collect::<Vec<_>>(),
        )
    };
    for bits in [20u32, 70, 400] {
        for (lu, lv, lg) in [
            (3usize, 2usize, 3usize),
            (4, 4, 1),
            (2, 5, 4),
            (7, 6, 6),
            (9, 8, 1),
        ] {
            for case in 0..6 {
                let g = exact_poly(&mut st, lg, bits);
                let u = exact_poly(&mut st, lu, bits);
                let v = exact_poly(&mut st, lv, bits);
                let long = exact(&mut st, 200).abs();
                let (ca, cb) = match case {
                    0 => (Number::from(1), Number::from(1)),
                    1 => (Number::from(2 * 3 * 5 * 7), Number::from(1)),
                    2 => (Number::from(1), long.clone()),
                    3 => (Number::from(6), Number::from(-15)),
                    4 => (&long * &Number::from(4), &long * &Number::from(-6)),
                    _ => (long.clone(), long.clone()),
                };
                let a = (&g * &u).scale(&ca);
                let b = (&g * &v).scale(&cb);
                let d = a.gcd(&b);
                check_gcd(&a, &b, &d);
                assert_eq!(
                    b.gcd(&a),
                    d,
                    "bits {bits} lengths {lu} {lv} {lg} case {case}"
                );
                // The same with the roles of the two, and against a multiple of itself.
                let m = a.scale(&Number::from(-3));
                check_gcd(&a, &m, &a.gcd(&m));
                // Over the rationals: Euclid's.
                let (da, db) = (exact(&mut st, 40).abs(), exact(&mut st, bits).abs());
                let (qa, qb) = (rat(&a, &da), rat(&b, &db));
                let want = euclid_xgcd(&qa, &qb).0;
                assert_eq!(
                    qa.gcd(&qb),
                    want,
                    "bits {bits} lengths {lu} {lv} {lg} case {case}"
                );
                assert_eq!(qb.gcd(&qa), want);
                let (ia, ib): (Polynomial<Rational>, Polynomial<Rational>) =
                    (a.clone().into(), b.clone().into());
                assert_eq!(ia.gcd(&ib), euclid_xgcd(&ia, &ib).0);
            }
        }
    }
}
