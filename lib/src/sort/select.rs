use core::cmp::Ordering;

/// Parts of at most this many elements are sorted by insertion sort.
const SHORT: usize = 12;

/// From this length on the pivot is the median of three medians of three.
const NINTHER: usize = 128;

/// How many lopsided partitions are forgiven before every pivot is a median of medians.
const LOPSIDED: u32 = 8;

/// Puts the element that a sort would leave at `index` there, with nothing greater before it
/// and nothing smaller after it, in `O(n)` on every input.
///
/// It is selection: finding the `index`-th smallest element (counting from 0) without sorting
/// the rest. The slice is reordered so that `arr[index]` holds the element a sort would put
/// there, every element before it is less than or equal to it and every element after it is
/// greater than or equal to it; the two parts are in no particular order. The three are
/// returned as `(before, nth, after)`, like [`slice::select_nth_unstable`].
///
/// The algorithm is introselect (Musser, 1997), quick select that watches its own progress:
///
/// * **Quick select.** A pivot is chosen and the part that holds `index` is partitioned into
///   the elements smaller than the pivot and the rest (Hoare's scheme, which exchanges only
///   misplaced pairs); the pivot lands between them, in its final place. If that place is
///   `index`, the work is done; otherwise it continues in the one part that holds `index`. With
///   pivots near the median the parts shrink geometrically and the comparisons add up to a
///   small multiple of `n`.
/// * **Pivots from a median of samples.** The median of the first, middle and last elements,
///   and from 128 elements on the median of three such medians (Tukey's ninther). Sorted and
///   reverse-sorted input gets the exact median this way.
/// * **Runs of equal elements in one pass.** A pivot equal to the element just before the
///   part, which is an earlier pivot and so a lower bound of the part, is the smallest
///   element of the part: the part is split into the elements equal to it, which are in place,
///   and the rest. Input with few distinct values, all-equal input included, is never
///   quadratic.
/// * **A median of medians when the pivots fail.** A partition that leaves less than an
///   eighth of the part on one side is lopsided. After eight of them every further pivot is
///   the median of the medians of groups of five (Blum, Floyd, Pratt, Rivest and Tarjan,
///   1973), itself found by this selection.
/// * **Short parts by insertion sort**, at most 12 elements.
/// * **The ends by one scan.** `index = 0` and `index = n − 1` are the minimum and the maximum,
///   found in `n − 1` comparisons and put in place by one swap.
///
/// # The worst case is linear
///
/// A partition of a part of `m` elements costs at most `m + 1` comparisons, and choosing its
/// pivot at most 12. Three kinds of partition follow one another:
///
/// * *Balanced* partitions leave at most `7m/8` elements, so all of them together cost a
///   geometric sum, at most `8·(n + 13)` comparisons.
/// * *Lopsided* partitions by a sampled pivot, and equal-element partitions that take out less
///   than an eighth of the part, are counted, and there are at most eight: at most
///   `8·(n + 13)` comparisons.
/// * *Equal-element* partitions that take out an eighth of the part or more are balanced in
///   the same sense.
///
/// After the eighth lopsided partition the pivot of a part of `m` elements is the median of the
/// `⌊m/5⌋` medians of groups of five: half of those medians are no greater than it, and each
/// brings two more elements of its group that are no greater, so at least `3m/10 − 3`
/// elements are no greater than the pivot, and as many no smaller. The part that is left has
/// at most `7m/10 + 3` elements, unless most of it is equal to the pivot, in which case the
/// next partition, around a pivot no smaller, takes at least `3m/10 − 3` elements out by the
/// same count. The cost `T(m)` of such a part then satisfies
/// `T(m) ≤ T(m/5) + T(7m/10 + 3) + c·m`: the median of the medians, the part that is left
/// and the grouping with the partition. Since `1/5 + 7/10 < 1`, `T(m) = O(m)`.
///
/// So the selection is `O(n)` comparisons and moves on every input, with a stack of
/// `O(log n)` frames once the median of medians is in use, and none before.
///
/// # Properties
///
/// * **Unstable**: equal elements may be reordered.
/// * **In place**: no allocation.
///
/// | Case                             | Comparisons       |
/// |----------------------------------|-------------------|
/// | `index` at either end            | `n − 1`           |
/// | Sorted, reverse-sorted, equal    | `≈ 2n`            |
/// | Average (random), the median     | `≈ 2.5n`          |
/// | Worst                            | `O(n)`            |
///
/// Measured: 2.4–2.9 comparisons an element on random input at any rank, at most 3.8 on organ
/// pipes, sawtooth, few distinct values and Musser's median-of-three killer, from 1000 to
/// 100,000 elements (a few hundred elements can cost more each, up to 7 at 200, where the
/// forgiven partitions weigh more); and at most 16.5 an element against McIlroy's adversary,
/// which answers each comparison so as to defeat the sampled pivots and is met by the medians
/// of medians.
///
/// # Panics
///
/// Panics if `index` is not below the length of `arr`, as [`slice::select_nth_unstable`] does
/// (so on every empty slice). If the [`Ord`] implementation of `T` panics, the panic is
/// propagated and `arr` is left in an unspecified order, but it still holds every original
/// element exactly once: elements are only ever swapped. An [`Ord`] that is not a total order
/// leaves `arr` in an unspecified order with every element exactly once as well.
///
/// # Examples
///
/// ```
/// use a::sort::select_nth;
///
/// let mut v = [5, 1, 4, 2, 8, 0, 3, 9, 7, 6];
/// let (before, nth, after) = select_nth(&mut v, 3);
/// assert_eq!(*nth, 3);
/// assert!(before.iter().all(|x| *x <= 3) && after.iter().all(|x| *x >= 3));
///
/// // The median of an odd number of elements.
/// let mut words = vec!["pear", "apple", "fig", "kiwi", "date"];
/// let (_, median, _) = select_nth(&mut words, 2);
/// assert_eq!(*median, "fig");
/// ```
#[track_caller]
pub fn select_nth<T: Ord>(arr: &mut [T], index: usize) -> (&mut [T], &mut T, &mut [T]) {
    select_nth_by(arr, index, T::cmp)
}

/// [`select_nth`] by a comparison function: puts the element that a sort by `compare` would
/// leave at `index` there, with nothing greater before it and nothing smaller after it, in
/// `O(n)` calls of `compare` on every input.
///
/// `compare` must be a total order of the elements. It is the way to select among floats,
/// which are not [`Ord`]: by [`f64::total_cmp`], or by [`PartialOrd::partial_cmp`] when there
/// is no NaN.
///
/// # Panics
///
/// Panics if `index` is not below the length of `arr`. If `compare` panics, the panic is
/// propagated and `arr` is left in an unspecified order with every original element exactly
/// once; so does a `compare` that is not a total order, without a panic.
///
/// # Examples
///
/// ```
/// use a::sort::select_nth_by;
///
/// // The third largest.
/// let mut v = [5, 1, 4, 2, 8, 0, 3, 9, 7, 6];
/// let (_, nth, _) = select_nth_by(&mut v, 2, |a, b| b.cmp(a));
/// assert_eq!(*nth, 7);
///
/// // The median of floats.
/// let mut x = [2.5, -1.0, 7.25, 0.5, 3.0];
/// let (_, median, _) = select_nth_by(&mut x, 2, f64::total_cmp);
/// assert_eq!(*median, 2.5);
/// ```
#[track_caller]
pub fn select_nth_by<T, F>(
    arr: &mut [T],
    index: usize,
    mut compare: F,
) -> (&mut [T], &mut T, &mut [T])
where
    F: FnMut(&T, &T) -> Ordering,
{
    let len = arr.len();
    assert!(
        index < len,
        "the index {index} is outside a slice of {len} elements"
    );
    select(arr, index, &mut |a, b| compare(a, b) == Ordering::Less);
    let (before, rest) = arr.split_at_mut(index);
    match rest.split_first_mut() {
        Some((nth, after)) => (before, nth, after),
        None => unreachable!("the index is below the length"),
    }
}

/// [`select_nth`] by a key: puts the element that a sort by `key` would leave at `index`
/// there, with no greater key before it and no smaller key after it, in `O(n)` calls of `key`
/// on every input.
///
/// `key` is called twice for each comparison, so it should be cheap.
///
/// # Panics
///
/// Panics if `index` is not below the length of `arr`. If `key` or the [`Ord`] implementation
/// of `K` panics, the panic is propagated and `arr` is left in an unspecified order with
/// every original element exactly once.
///
/// # Examples
///
/// ```
/// use a::sort::select_nth_by_key;
///
/// // The shortest word.
/// let mut words = vec!["pear", "apple", "fig", "banana"];
/// let (_, shortest, longer) = select_nth_by_key(&mut words, 0, |w| w.len());
/// assert_eq!(*shortest, "fig");
/// assert_eq!(longer.len(), 3);
///
/// // The element of the second smallest absolute value.
/// let mut v = [-7, 3, -1, 4, -2];
/// let (_, nth, _) = select_nth_by_key(&mut v, 1, |x: &i32| x.abs());
/// assert_eq!(*nth, -2);
/// ```
#[track_caller]
pub fn select_nth_by_key<T, K, F>(
    arr: &mut [T],
    index: usize,
    mut key: F,
) -> (&mut [T], &mut T, &mut [T])
where
    K: Ord,
    F: FnMut(&T) -> K,
{
    select_nth_by(arr, index, |a, b| key(a).cmp(&key(b)))
}

/// Puts the element of rank `k` of `v` at `k`, nothing greater before it and nothing smaller
/// after it; `k` is below the length.
fn select<T, F>(v: &mut [T], k: usize, less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    let len = v.len();
    if k == 0 {
        // The first of the smallest elements.
        let mut min = 0;
        for i in 1..len {
            if less(&v[i], &v[min]) {
                min = i;
            }
        }
        v.swap(0, min);
    } else if k == len - 1 {
        // The last of the largest elements.
        let mut max = 0;
        for i in 1..len {
            if !less(&v[i], &v[max]) {
                max = i;
            }
        }
        v.swap(len - 1, max);
    } else {
        select_in(v, 0, len, k, less, LOPSIDED);
    }
}

/// Selects the element of rank `k` of the whole slice within `v[lo..hi]`, which holds it:
/// nothing before `lo` is greater than an element of the part and nothing from `hi` on is
/// smaller. `forgiven` lopsided partitions are left before every pivot is a median of medians.
///
/// Every loop is bounded by the indices, so that a comparison that is not a total order can
/// neither index outside the slice nor loop for ever: each round leaves a part at least one
/// element shorter.
fn select_in<T, F>(
    v: &mut [T],
    mut lo: usize,
    mut hi: usize,
    k: usize,
    less: &mut F,
    mut forgiven: u32,
) where
    F: FnMut(&T, &T) -> bool,
{
    // The lengths of the last two parts whose pivot was a median of medians.
    let (mut older, mut old) = (usize::MAX, usize::MAX);
    loop {
        let len = hi - lo;
        if len <= SHORT {
            insertion(v, lo, hi, less);
            return;
        }
        let pivot = if forgiven == 0 {
            // Two partitions around medians of medians leave at most `7m/10 + 3` of `m`
            // elements. More than that means the comparison is not a total order, and nothing
            // is owed but the elements: without this a comparison that answers at random could
            // make every part one element shorter than the last, each at the cost of a
            // selection among its medians.
            if len > (older - 3 * (older / 10)).saturating_add(3) {
                return;
            }
            (older, old) = (old, len);
            median_of_medians(v, lo, hi, less)
        } else {
            sampled(v, lo, hi, less)
        };
        // The element before the part is a pivot of an enclosing partition and no greater than
        // anything in the part. A pivot that is no greater than it is equal to it, and the
        // smallest of the part: its copies are gathered at the left, where they are in place.
        if lo > 0 && !less(&v[lo - 1], &v[pivot]) {
            let rest = partition_equal(v, lo, hi, pivot, less);
            if k < rest {
                return;
            }
            if forgiven > 0 && rest - lo < len / 8 {
                forgiven -= 1;
            }
            lo = rest;
            continue;
        }
        let mid = partition(v, lo, hi, pivot, less);
        if forgiven > 0 && (mid - lo).min(hi - mid - 1) < len / 8 {
            forgiven -= 1;
        }
        match k.cmp(&mid) {
            Ordering::Equal => return,
            Ordering::Less => hi = mid,
            Ordering::Greater => lo = mid + 1,
        }
    }
}

/// Sorts `v[lo..hi]` by insertion.
fn insertion<T, F>(v: &mut [T], lo: usize, hi: usize, less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    for i in lo + 1..hi {
        let mut j = i;
        while j > lo && less(&v[j], &v[j - 1]) {
            v.swap(j, j - 1);
            j -= 1;
        }
    }
}

/// The index of the median of `v[a]`, `v[b]` and `v[c]`.
fn median3<T, F>(v: &[T], a: usize, b: usize, c: usize, less: &mut F) -> usize
where
    F: FnMut(&T, &T) -> bool,
{
    let ab = less(&v[a], &v[b]);
    let bc = less(&v[b], &v[c]);
    if ab == bc {
        // a < b < c, or a ≥ b ≥ c.
        return b;
    }
    let ac = less(&v[a], &v[c]);
    if ab == ac { c } else { a }
}

/// The index of a pivot of `v[lo..hi]` from a few samples: the median of three elements spread
/// over the part, or of three such medians.
fn sampled<T, F>(v: &[T], lo: usize, hi: usize, less: &mut F) -> usize
where
    F: FnMut(&T, &T) -> bool,
{
    let len = hi - lo;
    let mid = lo + len / 2;
    if len < NINTHER {
        return median3(v, lo, mid, hi - 1, less);
    }
    let step = len / 8;
    let a = median3(v, lo, lo + step, lo + 2 * step, less);
    let b = median3(v, mid - step, mid, mid + step, less);
    let c = median3(v, hi - 1 - 2 * step, hi - 1 - step, hi - 1, less);
    median3(v, a, b, c, less)
}

/// The index of the median of the medians of the groups of five of `v[lo..hi]`, which is longer
/// than [`SHORT`]. The medians are moved to the front of the part and their median is selected
/// among them.
fn median_of_medians<T, F>(v: &mut [T], lo: usize, hi: usize, less: &mut F) -> usize
where
    F: FnMut(&T, &T) -> bool,
{
    let groups = (hi - lo) / 5;
    for g in 0..groups {
        let start = lo + 5 * g;
        insertion(v, start, start + 5, less);
        // `lo + g` is in a group already done, or the first of this one.
        v.swap(lo + g, start + 2);
    }
    let mid = lo + groups / 2;
    // The element before `lo` is still no greater than any of the part's.
    select_in(v, lo, lo + groups, mid, less, 0);
    mid
}

/// Partitions `v[lo..hi]` around the element at `pivot`: the elements smaller than it, then
/// the pivot, then the rest. Returns where the pivot is.
fn partition<T, F>(v: &mut [T], lo: usize, hi: usize, pivot: usize, less: &mut F) -> usize
where
    F: FnMut(&T, &T) -> bool,
{
    v.swap(lo, pivot);
    let (mut i, mut j) = (lo + 1, hi);
    loop {
        while i < j && less(&v[i], &v[lo]) {
            i += 1;
        }
        while i < j && !less(&v[j - 1], &v[lo]) {
            j -= 1;
        }
        if i >= j {
            break;
        }
        v.swap(i, j - 1);
        i += 1;
        j -= 1;
    }
    v.swap(lo, i - 1);
    i - 1
}

/// Partitions `v[lo..hi]`, none of whose elements is smaller than the one at `pivot`, into the
/// elements equal to it and the greater ones. Returns where the greater ones start, which is
/// after `lo`.
fn partition_equal<T, F>(v: &mut [T], lo: usize, hi: usize, pivot: usize, less: &mut F) -> usize
where
    F: FnMut(&T, &T) -> bool,
{
    v.swap(lo, pivot);
    let (mut i, mut j) = (lo + 1, hi);
    loop {
        while i < j && !less(&v[lo], &v[i]) {
            i += 1;
        }
        while i < j && less(&v[lo], &v[j - 1]) {
            j -= 1;
        }
        if i >= j {
            break;
        }
        v.swap(i, j - 1);
        i += 1;
        j -= 1;
    }
    i
}
