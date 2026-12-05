[A](../../../README.md) › [Sorting](../../../README.md#sorting)

# Select

`select_nth` is selection: it finds the element that a sort would leave at an index, the `index`-th smallest counting from 0, without sorting the rest, in O(n) on every input. The slice is reordered so that the element is at `index`, nothing before it is greater and nothing after it is smaller; the two parts are in no particular order. The three are returned as `(before, nth, after)`, like `slice::select_nth_unstable`. `select_nth_by` takes a comparison function (the way to select among floats, by `f64::total_cmp`) and `select_nth_by_key` a key.

The algorithm is introselect (Musser, 1997), quick select that watches its own progress, with six parts:

- Quick select: a pivot is chosen and the part that holds `index` is partitioned into the elements smaller than the pivot and the rest (Hoare's scheme, which exchanges only misplaced pairs); the pivot lands between them, in its final place. If that place is `index` the work is done; otherwise it goes on in the one part that holds `index`. With pivots near the median the parts shrink geometrically, and the comparisons add up to a small multiple of n.
- Pivots from a median of samples: the median of the first, middle and last elements, and from 128 elements on the median of three such medians (Tukey's ninther). Sorted and reverse-sorted input gets the exact median this way.
- Runs of equal elements in one pass: a pivot equal to the element just before the part, which is an earlier pivot and so a lower bound of the part, is the smallest element of the part; the part is split into the elements equal to it, which are in place, and the rest. Input with few distinct values, all-equal input included, is never quadratic.
- A median of medians when the pivots fail: a partition that leaves less than an eighth of the part on one side is lopsided. After eight of them every further pivot is the median of the medians of groups of five (Blum, Floyd, Pratt, Rivest and Tarjan, 1973), itself found by this selection, which bounds the work on any input.
- Short parts by insertion sort, at most 12 elements.
- The ends by one scan: `index = 0` and `index = n − 1` are the minimum and the maximum, found in n−1 comparisons and put in place by one swap.

## Examples

Rust usage with integers:

```rust
use a::sort::select_nth;

fn main() {
  let mut v = vec![5, 1, 4, 2, 8, 0, 3, 9, 7, 6];
  let (before, nth, after) = select_nth(&mut v, 3);
  assert_eq!(*nth, 3);
  assert!(before.iter().all(|x| *x <= 3));
  assert!(after.iter().all(|x| *x >= 3));
}
```

The median of floats, by a comparison function:

```rust
use a::sort::select_nth_by;

fn main() {
  let mut x = vec![2.5, -1.0, 7.25, 0.5, 3.0];
  let (_, median, _) = select_nth_by(&mut x, 2, f64::total_cmp);
  assert_eq!(*median, 2.5);
}
```

By a key:

```rust
use a::sort::select_nth_by_key;

fn main() {
  let mut words = vec!["pear", "apple", "fig", "banana"];
  let (_, shortest, longer) = select_nth_by_key(&mut words, 0, |w| w.len());
  assert_eq!(*shortest, "fig");
  assert_eq!(longer.len(), 3);
}
```

## Efficiency

- Time complexity:
  - Worst: O(n)
  - Average: O(n)
  - Best: O(n)
- Comparisons:
  - `index` at either end: n−1
  - Sorted, reverse-sorted and all-equal input: about 2n
  - Random input: about 2.5n at the median, 2.4n–2.9n at any rank
  - Organ pipes, sawtooth, few distinct values, Musser's median-of-three killer: at most 3.8n, measured from 1000 to 100,000 elements; a few hundred elements can cost more an element, up to 7n at 200 (a rank next to an end of reversed input), where the forgiven partitions weigh more
  - Against McIlroy's adversary, which answers each comparison so as to defeat the sampled pivots: at most 16.5n (quick select alone is quadratic there)
- Space complexity: no allocation (in-place); O(1) stack until the pivots fail, O(log n) from then on, for the selection among the medians
- Stability: unstable (equal elements may be reordered)
- A comparison that panics leaves every element in the slice exactly once (elements are only ever swapped), and so does one that is not a total order, which can make neither an index out of bounds nor an endless loop: every loop is bounded by the indices of the part

## The worst case is linear

A partition of a part of m elements costs at most m+1 comparisons, and choosing its pivot from samples at most 12.

- Balanced partitions leave at most 7m/8 elements, so all of them together cost a geometric sum, at most 8(n + 13) comparisons.
- Lopsided partitions by a sampled pivot, and equal-element partitions that take out less than an eighth of the part, are counted, and there are at most eight: at most 8(n + 13) comparisons more.
- After the eighth, the pivot of a part of m elements is the median of the ⌊m/5⌋ medians of its groups of five. Half of those medians are no greater than it, and each brings two more elements of its group that are no greater: at least 3m/10 − 3 elements are no greater than the pivot, and as many are no smaller. So the part that is left has at most 7m/10 + 3 elements, unless most of it is equal to the pivot; and then the next partition, around a pivot that is no smaller, takes at least 3m/10 − 3 elements out by the same count. The cost T(m) of such a part satisfies T(m) ≤ T(m/5) + T(7m/10 + 3) + c·m: the median of the medians, the part that is left, and the grouping with the partition. Since 1/5 + 7/10 < 1, T(m) = O(m).

The same count guards against a comparison that is not an order: two partitions around medians of medians that leave more than 7m/10 + 3 of m elements prove it is none, and the selection stops there, with every element still in the slice.

## Use in `a::math::stats`

The median, the quantiles of all nine definitions, the median absolute deviation and the trimmed and winsorised means of [`a::math::stats`](../math/stats.md) are found by this selection on a copy of the data, in O(n) for one order statistic and O(n log k) for k of them, each selected within the part that the ones before left it.
