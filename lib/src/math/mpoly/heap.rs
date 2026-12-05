//! Products and division by heaps (Monagan and Pearce): the terms of the result come out in
//! the ring's order, the leading one first, from a binary heap that holds the next term of
//! each row of products, the rows of equal monomials chained.

use super::MPolynomial;
use super::coeff::Coefficient;
use super::terms::{key_add_checked, key_divides, key_sub};
use core::cmp::Ordering;

/// The end of a chain.
const NONE: usize = usize::MAX;

/// A binary heap of rows, the row of the greatest key at the top. A row is a number; its key is
/// held here, already turned over by the ring's mask, so that keys compare as words. A row
/// whose key is that of a row it meets on its way up the heap is chained to it instead of
/// taking a place.
pub(crate) struct Heap {
    /// The words of a key.
    w: usize,
    /// The key of each row.
    keys: Vec<u64>,
    /// The rows in the heap's order.
    heap: Vec<usize>,
    /// The next row of the chain of each row.
    next: Vec<usize>,
}

impl Heap {
    /// A heap of `rows` rows, none of them in it yet, of keys of `w` words.
    pub(crate) fn new(w: usize, rows: usize) -> Heap {
        Heap {
            w,
            keys: vec![0; rows * w],
            heap: Vec::new(),
            next: vec![NONE; rows],
        }
    }

    /// One more row, not in the heap: its number.
    pub(crate) fn add_row(&mut self) -> usize {
        self.keys.resize(self.keys.len() + self.w, 0);
        self.next.push(NONE);
        self.next.len() - 1
    }

    /// The key of the row `r`, to be written before the row is put in.
    #[inline]
    pub(crate) fn slot(&mut self, r: usize) -> &mut [u64] {
        &mut self.keys[r * self.w..(r + 1) * self.w]
    }

    #[inline]
    fn key(&self, r: usize) -> &[u64] {
        &self.keys[r * self.w..(r + 1) * self.w]
    }

    #[inline]
    fn compare(&self, a: usize, b: usize) -> Ordering {
        if self.w == 1 {
            self.keys[a].cmp(&self.keys[b])
        } else {
            self.key(a).cmp(self.key(b))
        }
    }

    /// Whether no row is in the heap.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// The greatest key, `None` when the heap is empty.
    #[inline]
    pub(crate) fn top(&self) -> Option<&[u64]> {
        self.heap.first().map(|&r| self.key(r))
    }

    /// Puts the row `r` in, with the key written in its slot.
    pub(crate) fn insert(&mut self, r: usize) {
        self.next[r] = NONE;
        // Where the row comes to rest on the way from a new leaf to the top.
        let leaf = self.heap.len();
        let mut at = leaf;
        while at > 0 {
            let parent = (at - 1) / 2;
            let other = self.heap[parent];
            match self.compare(r, other) {
                Ordering::Equal => {
                    self.next[r] = self.next[other];
                    self.next[other] = r;
                    return;
                }
                Ordering::Less => break,
                Ordering::Greater => at = parent,
            }
        }
        self.heap.push(r);
        let mut i = leaf;
        while i > at {
            let parent = (i - 1) / 2;
            self.heap[i] = self.heap[parent];
            i = parent;
        }
        self.heap[at] = r;
    }

    /// Takes the top of the heap out: the head of its chain.
    fn pop(&mut self) -> usize {
        let top = self.heap[0];
        let last = self.heap.pop().expect("a heap that is not empty");
        let n = self.heap.len();
        if n == 0 {
            return top;
        }
        let mut i = 0;
        loop {
            let mut child = 2 * i + 1;
            if child >= n {
                break;
            }
            if child + 1 < n
                && self.compare(self.heap[child + 1], self.heap[child]) == Ordering::Greater
            {
                child += 1;
            }
            if self.compare(self.heap[child], last) != Ordering::Greater {
                break;
            }
            self.heap[i] = self.heap[child];
            i = child;
        }
        self.heap[i] = last;
        top
    }

    /// Takes out every row of the greatest key: the rows are appended to `rows` and the key is
    /// written to `key`.
    ///
    /// # Panics
    ///
    /// Panics if the heap is empty.
    pub(crate) fn pop_all(&mut self, rows: &mut Vec<usize>, key: &mut [u64]) {
        key.copy_from_slice(self.top().expect("a heap that is not empty"));
        loop {
            let mut r = self.pop();
            while r != NONE {
                rows.push(r);
                r = self.next[r];
            }
            if self.top() != Some(&*key) {
                return;
            }
        }
    }
}

/// A field of a key did not hold a sum of the division: it goes again with wider fields.
pub(crate) struct Overflow;

/// A row of the division's heap: the products of the term `i` of the quotient by the divisor
/// `d` with the terms of that divisor, the next of them the term `j`.
struct Row {
    d: usize,
    i: usize,
    j: usize,
}

impl<T: Coefficient> MPolynomial<T> {
    /// The product of `a` and `b`, neither of them 0, of fields of one width that hold the keys
    /// of the product: a heap of one row a term of `a`, the row `i` the products of that term by
    /// the terms of `b` from the leading one down. The row `i + 1` comes in when the row `i`
    /// gives up its first product, which is the greater.
    pub(crate) fn heap_product(a: &Self, b: &Self) -> Self {
        let ctx = a.ring.ctx();
        let (w, mask) = (a.words(), a.ring.mask(a.bits));
        let (n, m) = (a.len(), b.len());
        let mut heap = Heap::new(w, n);
        // The term of `b` each row is at.
        let mut at = vec![0usize; n];
        let enter = |heap: &mut Heap, i: usize, j: usize| {
            let slot = heap.slot(i);
            for (((s, x), y), z) in slot.iter_mut().zip(a.key(i)).zip(b.key(j)).zip(&mask) {
                *s = (x + y) ^ z;
            }
            heap.insert(i);
        };
        enter(&mut heap, 0, 0);
        let mut keys = Vec::with_capacity((n + m) * w);
        let mut coeffs = Vec::with_capacity(n + m);
        let mut rows = Vec::new();
        let mut key = vec![0u64; w];
        let mut sum = T::sum(ctx);
        while !heap.is_empty() {
            rows.clear();
            heap.pop_all(&mut rows, &mut key);
            for &i in &rows {
                T::sum_add_mul(ctx, &mut sum, &a.coeffs[i], &b.coeffs[at[i]]);
            }
            for &i in &rows {
                if at[i] == 0 && i + 1 < n {
                    enter(&mut heap, i + 1, 0);
                }
                at[i] += 1;
                if at[i] < m {
                    enter(&mut heap, i, at[i]);
                }
            }
            let c = T::sum_take(ctx, &mut sum);
            if !c.is_zero() {
                keys.extend(key.iter().zip(&mask).map(|(x, z)| x ^ z));
                coeffs.push(c);
            }
        }
        MPolynomial::from_sorted(&a.ring, a.bits, keys, coeffs)
    }

    /// The division of `f` by the divisors `d`, none of them 0, all with fields of `bits` bits:
    /// the quotients and the remainder of [`MPolynomial::div_rem`]. With `exact` it stops at
    /// the first term that no leading term divides, and gives `None`.
    ///
    /// The terms of `f - Σ qᵢdᵢ` come from the greatest down, each once: the greater of the
    /// next term of `f` and the top of a heap of one row a term of a quotient, the row of the
    /// term `t` of `qᵢ` the products of `t` by the terms of `dᵢ` after the leading one. A term
    /// that the leading term of a divisor divides gives the next term of that quotient and its
    /// row; another goes to the remainder.
    ///
    /// # Errors
    ///
    /// [`Overflow`] when a field of `bits` bits does not hold a monomial of the division.
    pub(crate) fn heap_division(
        f: &Self,
        d: &[&Self],
        bits: u32,
        exact: bool,
    ) -> Result<Option<(Vec<Self>, Self)>, Overflow> {
        let ring = &f.ring;
        let ctx = ring.ctx();
        let w = ring.words(bits);
        let (mask, top) = (ring.mask(bits), ring.top(bits));
        debug_assert!(f.bits == bits && d.iter().all(|x| x.bits == bits && !x.is_zero()));
        let mut heap = Heap::new(w, 0);
        let mut info: Vec<Row> = Vec::new();
        let mut qkeys: Vec<Vec<u64>> = vec![Vec::new(); d.len()];
        let mut qcoeffs: Vec<Vec<T>> = vec![Vec::new(); d.len()];
        let mut rkeys: Vec<u64> = Vec::new();
        let mut rcoeffs: Vec<T> = Vec::new();
        let mut rows = Vec::new();
        // The key of the term at hand: turned over by the mask, then as it is.
        let mut key = vec![0u64; w];
        let mut sum = T::sum(ctx);
        let mut next = 0;
        // Writes the key of the row `r` and puts it in the heap.
        let enter = |heap: &mut Heap, qkeys: &[Vec<u64>], r: usize, row: &Row| {
            let q = &qkeys[row.d][row.i * w..(row.i + 1) * w];
            let slot = heap.slot(r);
            if !key_add_checked(q, d[row.d].key(row.j), &top, slot) {
                return Err(Overflow);
            }
            for (s, z) in slot.iter_mut().zip(&mask) {
                *s ^= z;
            }
            heap.insert(r);
            Ok(())
        };
        loop {
            // Which holds the greatest term left: `f`, the heap or both.
            let side = match (next < f.len(), heap.top()) {
                (false, None) => break,
                (true, None) => Ordering::Greater,
                (false, Some(_)) => Ordering::Less,
                (true, Some(t)) => {
                    let k = f.key(next);
                    if w == 1 {
                        (k[0] ^ mask[0]).cmp(&t[0])
                    } else {
                        k.iter()
                            .zip(&mask)
                            .map(|(x, z)| x ^ z)
                            .cmp(t.iter().copied())
                    }
                }
            };
            rows.clear();
            let c = if side == Ordering::Greater {
                for ((k, x), z) in key.iter_mut().zip(f.key(next)).zip(&mask) {
                    *k = x ^ z;
                }
                f.coeffs[next].clone()
            } else {
                heap.pop_all(&mut rows, &mut key);
                for &r in &rows {
                    let row = &info[r];
                    T::sum_add_mul(
                        ctx,
                        &mut sum,
                        &qcoeffs[row.d][row.i],
                        &d[row.d].coeffs[row.j],
                    );
                }
                let s = T::sum_take(ctx, &mut sum);
                if side == Ordering::Equal {
                    T::sub(ctx, &f.coeffs[next], &s)
                } else {
                    T::neg(ctx, &s)
                }
            };
            if side != Ordering::Less {
                next += 1;
            }
            for &r in &rows {
                let row = &mut info[r];
                row.j += 1;
                if row.j < d[row.d].len() {
                    enter(&mut heap, &qkeys, r, &info[r])?;
                }
            }
            if c.is_zero() {
                continue;
            }
            for (k, z) in key.iter_mut().zip(&mask) {
                *k ^= z;
            }
            let step = d.iter().enumerate().find_map(|(i, x)| {
                if !key_divides(x.key(0), &key, &top) {
                    return None;
                }
                let lead = &x.coeffs[0];
                if lead.is_one() {
                    Some((i, c.clone()))
                } else {
                    T::div(ctx, &c, lead).map(|k| (i, k))
                }
            });
            match step {
                Some((i, k)) => {
                    let at = qkeys[i].len();
                    qkeys[i].resize(at + w, 0);
                    key_sub(&key, d[i].key(0), &mut qkeys[i][at..]);
                    qcoeffs[i].push(k);
                    if d[i].len() > 1 {
                        let r = heap.add_row();
                        info.push(Row {
                            d: i,
                            i: qcoeffs[i].len() - 1,
                            j: 1,
                        });
                        enter(&mut heap, &qkeys, r, &info[r])?;
                    }
                }
                None if exact => return Ok(None),
                None => {
                    rkeys.extend_from_slice(&key);
                    rcoeffs.push(c);
                }
            }
        }
        let q = qkeys
            .into_iter()
            .zip(qcoeffs)
            .map(|(k, c)| MPolynomial::from_sorted(ring, bits, k, c))
            .collect();
        Ok(Some((
            q,
            MPolynomial::from_sorted(ring, bits, rkeys, rcoeffs),
        )))
    }
}
