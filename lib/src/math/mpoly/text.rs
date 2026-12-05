//! The text of a polynomial, written and read.

use super::MPolynomial;
use super::coeff::Coefficient;
use super::ring::Ring;
use crate::math::numbers::Number;
use core::fmt;

impl<T: Coefficient> fmt::Display for MPolynomial<T> {
    /// Writes the terms from the leading one down: `3*x^2*y - z + 1`, `0` for the zero
    /// polynomial; a fraction as `3/4*x`. [`Ring::parse`] reads it back.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return f.write_str("0");
        }
        let ctx = self.ring.ctx();
        for (i, (c, e)) in self.terms().enumerate() {
            let negative = c.is_negative();
            match (i == 0, negative) {
                (true, true) => f.write_str("-")?,
                (true, false) => {}
                (false, true) => f.write_str(" - ")?,
                (false, false) => f.write_str(" + ")?,
            }
            let constant = e.iter().all(|&x| x == 0);
            let unit = c.is_one() || (negative && T::neg(ctx, c).is_one());
            let mut star = false;
            if constant || !unit {
                c.write(f, true)?;
                star = true;
            }
            for (name, &x) in self.ring.d.names.iter().zip(&e) {
                if x == 0 {
                    continue;
                }
                if star {
                    f.write_str("*")?;
                }
                star = true;
                f.write_str(name)?;
                if x > 1 {
                    write!(f, "^{x}")?;
                }
            }
        }
        Ok(())
    }
}

/// Why a text is not a polynomial of a ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseMPolynomialError {
    at: usize,
    what: &'static str,
}

impl ParseMPolynomialError {
    /// The byte of the text at which it stops being a polynomial.
    pub fn position(&self) -> usize {
        self.at
    }
}

impl fmt::Display for ParseMPolynomialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.what, self.at)
    }
}

impl std::error::Error for ParseMPolynomialError {}

struct Parser<'a, T: Coefficient> {
    ring: &'a Ring<T>,
    s: &'a [u8],
    at: usize,
}

type Parsed<T> = Result<MPolynomial<T>, ParseMPolynomialError>;

impl<T: Coefficient> Parser<'_, T> {
    fn fail<X>(&self, what: &'static str) -> Result<X, ParseMPolynomialError> {
        Err(ParseMPolynomialError { at: self.at, what })
    }

    fn peek(&mut self) -> Option<u8> {
        while self.s.get(self.at).is_some_and(u8::is_ascii_whitespace) {
            self.at += 1;
        }
        self.s.get(self.at).copied()
    }

    fn eat(&mut self, c: u8) -> bool {
        let found = self.peek() == Some(c);
        self.at += usize::from(found);
        found
    }

    fn digits(&mut self) -> Option<&str> {
        self.peek();
        let from = self.at;
        while self.s.get(self.at).is_some_and(u8::is_ascii_digit) {
            self.at += 1;
        }
        (self.at > from).then(|| core::str::from_utf8(&self.s[from..self.at]).expect("digits"))
    }

    /// A sum of terms.
    fn sum(&mut self) -> Parsed<T> {
        let mut total = if self.eat(b'-') {
            -&self.product()?
        } else {
            self.eat(b'+');
            self.product()?
        };
        loop {
            if self.eat(b'+') {
                total = &total + &self.product()?;
            } else if self.eat(b'-') {
                total = &total - &self.product()?;
            } else {
                return Ok(total);
            }
        }
    }

    /// A product of powers, and quotients by constants.
    fn product(&mut self) -> Parsed<T> {
        let mut total = self.power()?;
        loop {
            if self.eat(b'*') {
                total = &total * &self.power()?;
            } else if self.eat(b'/') {
                let d = self.power()?;
                if !d.is_constant() || d.is_zero() {
                    return self.fail("a division by what is not a constant, or by 0");
                }
                let ctx = self.ring.ctx();
                let quotients: Option<Vec<T>> = total
                    .coeffs
                    .iter()
                    .map(|c| T::div(ctx, c, &d.coeffs[0]))
                    .collect();
                match quotients {
                    Some(q) => total.coeffs = q,
                    None => return self.fail("a division the coefficients do not have"),
                }
            } else {
                return Ok(total);
            }
        }
    }

    fn power(&mut self) -> Parsed<T> {
        let base = self.atom()?;
        if !self.eat(b'^') {
            return Ok(base);
        }
        match self.digits().and_then(|d| d.parse::<u64>().ok()) {
            Some(e) => Ok(base.pow(e)),
            None => self.fail("an exponent that is not an integer of one word"),
        }
    }

    fn atom(&mut self) -> Parsed<T> {
        if self.eat(b'(') {
            let inner = self.sum()?;
            return if self.eat(b')') {
                Ok(inner)
            } else {
                self.fail("no closing parenthesis")
            };
        }
        if let Some(d) = self.digits() {
            let n: Number = d.parse().expect("digits are an integer");
            return Ok(self.ring.integer(&n));
        }
        self.peek();
        let text = core::str::from_utf8(&self.s[self.at..]).expect("a boundary of the text");
        let end = text
            .char_indices()
            .find(|&(_, c)| !(c.is_alphanumeric() || c == '_'))
            .map_or(text.len(), |(i, _)| i);
        match self.ring.variable(&text[..end]) {
            Some(v) if end > 0 => {
                self.at += end;
                Ok(v)
            }
            _ => self.fail("neither a number, a variable of the ring nor a parenthesis"),
        }
    }
}

impl<T: Coefficient> Ring<T> {
    /// The polynomial of a text: sums, differences and products of integers and the ring's
    /// variables, powers `^` to an integer, parentheses, and `/` by a constant where the
    /// coefficients have the quotient (`x/2` over the rationals and the prime fields, `4*x/2`
    /// but not `x/2` over the integers). What [`MPolynomial`]'s `Display` writes is read back.
    ///
    /// # Errors
    ///
    /// The place at which the text stops being such an expression.
    ///
    /// # Panics
    ///
    /// Panics if an exponent of the result passes 64 bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedLex);
    /// let p = r.parse("(x - y/2)^2").unwrap();
    /// assert_eq!(p.to_string(), "x^2 - x*y + 1/4*y^2");
    /// assert_eq!(r.parse(&p.to_string()).unwrap(), p);
    /// assert_eq!(r.parse("x + z").unwrap_err().position(), 4);
    /// ```
    pub fn parse(&self, text: &str) -> Result<MPolynomial<T>, ParseMPolynomialError> {
        let mut p = Parser {
            ring: self,
            s: text.as_bytes(),
            at: 0,
        };
        let value = p.sum()?;
        if p.peek().is_some() {
            return p.fail("text after the polynomial");
        }
        Ok(value)
    }
}
