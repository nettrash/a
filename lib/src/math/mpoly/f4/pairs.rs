//! The critical pairs of a Gröbner basis computation, kept by Gebauer and Möller's update
//! ("On an installation of Buchberger's algorithm", JSC 1988), in the form of Becker and
//! Weispfenning's book (the procedure `Update`): it needs the leading monomials alone.

use super::monomial::{Mono, Table};

/// A critical pair of the elements `i < j` of the basis.
#[derive(Clone, Debug)]
pub(super) struct Pair {
    pub(super) i: usize,
    pub(super) j: usize,
    /// The least common multiple of the two leading monomials.
    pub(super) lcm: Mono,
    /// The degree the pair is selected by: of the least common multiple where the order is
    /// graded, the sugar otherwise.
    pub(super) degree: u64,
}

/// The leading monomials of a basis, and the pairs that are still to be reduced.
#[derive(Debug, Default)]
pub(super) struct Pairs {
    /// The leading monomial of each element.
    pub(super) lead: Vec<Mono>,
    /// The sugar of each element: the degree it would have were the computation homogeneous.
    pub(super) sugar: Vec<u64>,
    /// Whether a later element's leading monomial divides this one's: such an element makes no
    /// new pairs and reduces nothing.
    pub(super) redundant: Vec<bool>,
    /// The pairs to reduce.
    pub(super) pairs: Vec<Pair>,
}

impl Pairs {
    /// Adds an element of the leading monomial `h` and the sugar `sugar` to the basis: the old
    /// pairs that the new element makes useless are dropped (criterion B), and of the pairs of
    /// the new element those are kept that no other of them makes useless (criteria M and F)
    /// and whose leading monomials have a variable in common (Buchberger's first criterion).
    pub(super) fn update(&mut self, table: &mut Table, h: Mono, sugar: u64) {
        let k = self.lead.len();
        let mut buffer = Vec::new();
        let lcms: Vec<Mono> = self
            .lead
            .iter()
            .map(|&g| table.lcm(g, h, &mut buffer))
            .collect();
        // Criterion B.
        self.pairs
            .retain(|q| !(table.divides(h, q.lcm) && lcms[q.i] != q.lcm && lcms[q.j] != q.lcm));
        // Criteria M and F: a pair stays if the two leading monomials are coprime, or if the
        // least common multiple of no pair still waiting, and of no pair already kept, divides
        // its own.
        let waiting: Vec<usize> = (0..k).filter(|&i| !self.redundant[i]).collect();
        let mut kept: Vec<usize> = Vec::new();
        for (at, &i) in waiting.iter().enumerate() {
            let own = lcms[i];
            let stays = table.coprime(self.lead[i], h)
                || !(waiting[at + 1..]
                    .iter()
                    .chain(&kept)
                    .any(|&o| table.divides(lcms[o], own)));
            if stays {
                kept.push(i);
            }
        }
        let degree_h = table.degree(h);
        for i in kept {
            if table.coprime(self.lead[i], h) {
                continue;
            }
            let lcm = lcms[i];
            let degree = if table.shape.graded {
                table.get(lcm)[0]
            } else {
                let d = table.degree(lcm);
                (self.sugar[i].saturating_add(d - table.degree(self.lead[i])))
                    .max(sugar.saturating_add(d - degree_h))
            };
            self.pairs.push(Pair {
                i,
                j: k,
                lcm,
                degree,
            });
        }
        for i in 0..k {
            if !self.redundant[i] && table.divides(h, self.lead[i]) {
                self.redundant[i] = true;
            }
        }
        self.lead.push(h);
        self.sugar.push(sugar);
        self.redundant.push(false);
    }

    /// Takes the pairs of the least degree out of the list, with that degree.
    pub(super) fn select(&mut self) -> (u64, Vec<Pair>) {
        let least = self
            .pairs
            .iter()
            .map(|q| q.degree)
            .min()
            .expect("a pair to select");
        let (chosen, rest) = core::mem::take(&mut self.pairs)
            .into_iter()
            .partition(|q| q.degree == least);
        self.pairs = rest;
        (least, chosen)
    }
}
