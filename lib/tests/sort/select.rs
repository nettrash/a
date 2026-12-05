use a::sort::{select_nth, select_nth_by, select_nth_by_key};
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Scales an exhaustive or randomised test down when it runs under Miri.
fn size(normal: usize, miri: usize) -> usize {
    if cfg!(miri) { miri } else { normal }
}

/// Small deterministic xorshift generator, so the tests need no extra dependencies.
fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Shuffles `v` in place (Fisher–Yates).
fn shuffle<T>(v: &mut [T], state: &mut u64) {
    for i in (1..v.len()).rev() {
        v.swap(i, (xorshift(state) % (i as u64 + 1)) as usize);
    }
}

/// Calls `f` with every permutation of `0..n` (Heap's algorithm).
fn for_each_permutation(n: usize, f: &mut impl FnMut(&[usize])) {
    fn go(k: usize, v: &mut [usize], f: &mut impl FnMut(&[usize])) {
        if k <= 1 {
            f(v);
            return;
        }
        for i in 0..k - 1 {
            go(k - 1, v, f);
            if k % 2 == 1 {
                v.swap(0, k - 1);
            } else {
                v.swap(i, k - 1);
            }
        }
        go(k - 1, v, f);
    }
    let mut v: Vec<usize> = (0..n).collect();
    go(n, &mut v, f);
}

/// Calls `f` with every sequence of length `len` over the keys `0..keys`.
fn for_each_sequence(len: u32, keys: u8, f: &mut impl FnMut(&[u8])) {
    for code in 0..(keys as usize).pow(len) {
        let mut c = code;
        let v: Vec<u8> = (0..len)
            .map(|_| {
                let d = (c % keys as usize) as u8;
                c /= keys as usize;
                d
            })
            .collect();
        f(&v);
    }
}

/// Selects the element of rank `k` of a copy of `keys` and checks it against a full sort: the
/// element, the two parts on either side of it and the three returned slices.
#[track_caller]
fn assert_selects<K: Ord + Clone + std::fmt::Debug>(keys: &[K], k: usize) {
    let mut sorted = keys.to_vec();
    sorted.sort();
    let mut v = keys.to_vec();
    {
        let (before, nth, after) = select_nth(&mut v, k);
        assert_eq!(before.len(), k);
        assert_eq!(after.len(), keys.len() - k - 1);
        assert_eq!(*nth, sorted[k], "the element of rank {k}");
        assert!(before.iter().all(|x| *x <= *nth), "a greater one before");
        assert!(after.iter().all(|x| *x >= *nth), "a smaller one after");
    }
    assert_eq!(v[k], sorted[k]);
    // The same elements.
    v.sort();
    assert_eq!(v, sorted);
}

/// [`assert_selects`] at the ranks that matter: the ends, their neighbours, the middle and a
/// few in between.
#[track_caller]
fn assert_selects_at_several<K: Ord + Clone + std::fmt::Debug>(keys: &[K]) {
    let n = keys.len();
    if n == 0 {
        return;
    }
    let mut ks = vec![
        0,
        1,
        n / 10,
        n / 4,
        n / 2,
        (n / 2).saturating_sub(1),
        n - n / 4 - 1,
        n.saturating_sub(2),
        n - 1,
    ];
    ks.retain(|k| *k < n);
    ks.sort_unstable();
    ks.dedup();
    for k in ks {
        assert_selects(keys, k);
    }
}

/// The shapes that defeat one pivot rule or another, each of `n` elements.
fn shapes(n: usize, state: &mut u64) -> Vec<(&'static str, Vec<u64>)> {
    let m = n as u64;
    vec![
        ("sorted", (0..m).collect()),
        ("reversed", (0..m).rev().collect()),
        ("all equal", vec![7; n]),
        ("organ pipe", (0..m).map(|i| i.min(m - 1 - i)).collect()),
        (
            "inverted organ pipe",
            (0..m).map(|i| m - i.min(m - 1 - i)).collect(),
        ),
        ("median-of-three killer", median_of_three_killer(n)),
        ("random", (0..n).map(|_| xorshift(state)).collect()),
        ("two values", (0..n).map(|_| xorshift(state) % 2).collect()),
        ("few values", (0..n).map(|_| xorshift(state) % 7).collect()),
        ("sawtooth", (0..m).map(|i| i % 13).collect()),
        (
            "sorted but the first",
            std::iter::once(m)
                .chain(0..m.saturating_sub(1))
                .take(n)
                .collect(),
        ),
        (
            "many equal, few others",
            (0..m).map(|i| if i % 97 == 0 { i } else { 5 }).collect(),
        ),
    ]
}

/// Musser's sequence, on which the median of the first, middle and last elements is always
/// one of the two smallest: `1, k+1, 3, k+3, …, 2, 4, 6, …` for `n = 2k`.
fn median_of_three_killer(n: usize) -> Vec<u64> {
    let k = n / 2;
    let mut v = vec![0u64; n];
    for i in 0..k {
        if i % 2 == 0 {
            v[i] = i as u64 + 1;
        } else {
            v[i] = (k + i + usize::from(!k.is_multiple_of(2))) as u64;
        }
        v[k + i] = 2 * (i as u64 + 1);
    }
    if n % 2 == 1 {
        v[n - 1] = n as u64;
    }
    v
}

#[test]
#[should_panic(expected = "the index 0 is outside a slice of 0 elements")]
fn panics_on_an_empty_slice() {
    let mut v: Vec<i32> = vec![];
    select_nth(&mut v, 0);
}

#[test]
#[should_panic(expected = "the index 3 is outside a slice of 3 elements")]
fn panics_on_an_index_at_the_length() {
    let mut v = vec![3, 1, 2];
    select_nth(&mut v, 3);
}

#[test]
#[should_panic(expected = "outside a slice")]
fn by_key_panics_on_an_index_past_the_length() {
    let mut v = vec![3, 1, 2];
    select_nth_by_key(&mut v, 7, |x| *x);
}

#[test]
fn selects_in_a_single_element() {
    let mut v = vec![42];
    let (before, nth, after) = select_nth(&mut v, 0);
    assert_eq!((before.len(), *nth, after.len()), (0, 42, 0));
}

#[test]
fn selects_in_two_elements() {
    for keys in [[1, 2], [2, 1], [1, 1]] {
        assert_selects(&keys, 0);
        assert_selects(&keys, 1);
    }
}

#[test]
fn selects_every_rank_of_short_slices() {
    let mut state = 0x5E1E_C700_5E1E_C700;
    for len in 1..size(70, 20) {
        for modulus in [2, 5, u64::MAX] {
            let keys: Vec<u64> = (0..len).map(|_| xorshift(&mut state) % modulus).collect();
            for k in 0..len {
                assert_selects(&keys, k);
            }
        }
    }
}

#[test]
fn selects_in_every_permutation_up_to_7() {
    for n in 1..=size(7, 5) {
        for_each_permutation(n, &mut |p| {
            for k in 0..n {
                let mut v = p.to_vec();
                let (before, nth, after) = select_nth(&mut v, k);
                assert_eq!(*nth, k);
                assert!(before.iter().all(|x| *x < k) && after.iter().all(|x| *x > k));
            }
        });
    }
}

#[test]
fn selects_in_every_sequence_over_few_keys() {
    for (len, keys) in [(size(9, 6) as u32, 2u8), (size(7, 4) as u32, 3)] {
        for l in 1..=len {
            for_each_sequence(l, keys, &mut |s| {
                for k in 0..s.len() {
                    assert_selects(s, k);
                }
            });
        }
    }
}

#[test]
fn selects_in_every_permutation_of_a_part_sorted_by_insertion() {
    // Parts of at most 12 elements are sorted outright; 13 is the shortest slice that is
    // partitioned first.
    let mut state = 0x1357_9BDF_0246_8ACE;
    for n in [12, 13, 14, 25, 26] {
        for _ in 0..size(200, 5) {
            let mut v: Vec<usize> = (0..n).collect();
            shuffle(&mut v, &mut state);
            for k in 0..n {
                assert_selects(&v, k);
            }
        }
    }
}

#[test]
fn selects_in_adversarial_shapes_of_every_size() {
    let mut state = 0xADFE_25A1_ADFE_25A1;
    let sizes: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 2, 3, 13, 100, 131, 400]
    } else {
        (0..40)
            .chain([64, 100, 127, 128, 129, 255, 1000, 4096, 10_000, 100_000])
            .collect()
    };
    for n in sizes {
        for (name, keys) in shapes(n, &mut state) {
            assert_eq!(keys.len(), n, "{name}");
            assert_selects_at_several(&keys);
        }
    }
}

#[test]
fn selects_strings_and_heap_owning_elements() {
    let mut words = vec![
        "pear", "apple", "banana", "apple", "fig", "kiwi", "date", "plum", "lime", "cherry",
    ];
    let (_, nth, _) = select_nth(&mut words, 4);
    assert_eq!(*nth, "date");

    let mut state = 0x1EAF_5EED_1EAF_5EED;
    let v: Vec<String> = (0..300)
        .map(|_| format!("{:03}", xorshift(&mut state) % 1000))
        .collect();
    assert_selects_at_several(&v);
}

#[test]
fn selects_large_elements() {
    let mut state = 0x0B16_0B16_0B16_0B16;
    let v: Vec<[u64; 32]> = (0..size(3000, 200))
        .map(|_| [xorshift(&mut state) % 50; 32])
        .collect();
    assert_selects_at_several(&v);
}

#[test]
fn selects_zero_sized_elements() {
    for len in 1..40 {
        let mut v = vec![(); len];
        for k in [0, len / 2, len - 1] {
            let (before, _, after) = select_nth(&mut v, k);
            assert_eq!((before.len(), after.len()), (k, len - k - 1));
        }
    }
}

#[test]
fn selects_in_a_subslice_and_leaves_the_rest_untouched() {
    let mut v: Vec<u32> = (0..60).map(|i| (i * 17) % 60).collect();
    let before = v.clone();
    select_nth(&mut v[5..55], 20);
    let mut middle = before[5..55].to_vec();
    middle.sort_unstable();
    assert_eq!(&v[..5], &before[..5]);
    assert_eq!(v[25], middle[20]);
    assert_eq!(&v[55..], &before[55..]);
}

#[test]
fn by_selects_by_the_comparison() {
    let mut state = 0xC0DE_C0DE_C0DE_C0DE;
    for n in [1, 2, 13, 200, size(5000, 300)] {
        let keys: Vec<u64> = (0..n).map(|_| xorshift(&mut state) % 1000).collect();
        let mut descending = keys.clone();
        descending.sort_unstable_by(|a, b| b.cmp(a));
        for k in [0, n / 3, n / 2, n - 1] {
            let mut v = keys.clone();
            let (before, nth, after) = select_nth_by(&mut v, k, |a, b| b.cmp(a));
            assert_eq!(*nth, descending[k]);
            assert!(before.iter().all(|x| *x >= *nth) && after.iter().all(|x| *x <= *nth));
        }
    }
}

#[test]
fn by_selects_floats_by_a_total_order() {
    let mut state = 0xF10A_F10A_F10A_F10A;
    let n = size(2000, 150);
    let mut keys: Vec<f64> = (0..n)
        .map(|_| (xorshift(&mut state) % 10_000) as f64 / 8.0 - 300.0)
        .collect();
    keys[3] = f64::NAN;
    keys[17] = -0.0;
    keys[40] = f64::NEG_INFINITY;
    keys[41] = f64::INFINITY;
    let mut sorted = keys.clone();
    sorted.sort_by(f64::total_cmp);
    for k in [0, 1, n / 2, n - 2, n - 1] {
        let mut v = keys.clone();
        let (_, nth, _) = select_nth_by(&mut v, k, f64::total_cmp);
        assert_eq!(nth.to_bits(), sorted[k].to_bits());
    }
}

#[test]
fn by_key_selects_by_the_key_and_keeps_the_elements() {
    let mut state = 0x0DD5_0DD5_0DD5_0DD5;
    let n = size(3000, 200);
    let pairs: Vec<(u32, usize)> = (0..n)
        .map(|i| ((xorshift(&mut state) % 500) as u32, i))
        .collect();
    let mut keys: Vec<u32> = pairs.iter().map(|p| p.0).collect();
    keys.sort_unstable();
    for k in [0, n / 4, n / 2, n - 1] {
        let mut v = pairs.clone();
        {
            let (before, nth, after) = select_nth_by_key(&mut v, k, |p| p.0);
            assert_eq!(nth.0, keys[k]);
            assert!(before.iter().all(|p| p.0 <= nth.0) && after.iter().all(|p| p.0 >= nth.0));
        }
        // Every element, with its payload, exactly once.
        let mut ids: Vec<usize> = v.iter().map(|p| p.1).collect();
        ids.sort_unstable();
        assert!(ids.iter().copied().eq(0..n));
        assert!(v.iter().all(|p| pairs[p.1] == *p));
    }
}

/// The number of comparisons of one selection at rank `k`, checked against a sort.
fn comparisons(keys: &[u64], k: usize) -> usize {
    let mut count = 0usize;
    let mut v = keys.to_vec();
    let got = *select_nth_by(&mut v, k, |a, b| {
        count += 1;
        a.cmp(b)
    })
    .1;
    let mut sorted = keys.to_vec();
    sorted.sort_unstable();
    assert_eq!(got, sorted[k]);
    count
}

#[test]
fn the_ends_cost_n_minus_1_comparisons() {
    let mut state = 0xE0D5_E0D5_E0D5_E0D5;
    for n in 1..size(300, 60) {
        let keys: Vec<u64> = (0..n).map(|_| xorshift(&mut state) % 50).collect();
        assert_eq!(comparisons(&keys, 0), n - 1);
        assert_eq!(comparisons(&keys, n - 1), n - 1);
    }
}

#[test]
fn every_shape_costs_a_linear_number_of_comparisons() {
    // The most seen over these shapes and ranks is under 4 comparisons an element; sorted
    // input, whose sampled pivots are exact medians, takes 2.
    let mut state = 0x11EA_11EA_11EA_11EA;
    for n in [size(1000, 200), size(10_000, 500), size(100_000, 1000)] {
        for (name, keys) in shapes(n, &mut state) {
            let mut most = 0;
            for k in [1, n / 4, n / 2, n - 2] {
                let c = comparisons(&keys, k);
                // Below a thousand elements the eight forgiven partitions weigh more.
                let bound = if n < 1000 { 10 * n } else { 6 * n };
                assert!(c <= bound, "{name}, n = {n}, k = {k}: {c} comparisons");
                most = most.max(c);
            }
            println!("{name}, n = {n}: {:.2} an element", most as f64 / n as f64);
        }
    }
}

#[test]
fn the_median_of_random_input_costs_about_2_5n_comparisons() {
    let n = size(20_000, 600);
    let mut state = 0x0BAD_C0FF_EE00_D00D;
    let mut total = 0;
    let rounds = size(20, 2);
    for _ in 0..rounds {
        let mut v: Vec<u64> = (0..n as u64).collect();
        shuffle(&mut v, &mut state);
        total += comparisons(&v, n / 2);
    }
    let mean = total as f64 / rounds as f64 / n as f64;
    println!("random, the median of {n}: {mean:.2} an element");
    assert!(mean < 3.5, "{mean} comparisons an element");
}

/// The state of McIlroy's adversary ("A Killer Adversary for Quicksort", 1999). Elements start
/// out as "gas", greater than every other value; a comparison between two gas elements
/// freezes one of them to the next smallest value, choosing the one that is not the likely
/// pivot (the gas element compared most recently). Values only ever go from gas to solid, so
/// the answers are consistent with the final values, a total order; but a selection that
/// relies on sampled pivots alone is driven to quadratic time.
struct Adversary {
    values: Vec<usize>,
    solid: usize,
    candidate: usize,
    comparisons: usize,
}

impl Adversary {
    const GAS: usize = usize::MAX;

    fn compare(&mut self, x: usize, y: usize) -> Ordering {
        self.comparisons += 1;
        if self.values[x] == Self::GAS && self.values[y] == Self::GAS {
            let frozen = if x == self.candidate { x } else { y };
            self.values[frozen] = self.solid;
            self.solid += 1;
        }
        if self.values[x] == Self::GAS {
            self.candidate = x;
        } else if self.values[y] == Self::GAS {
            self.candidate = y;
        }
        self.values[x].cmp(&self.values[y])
    }
}

#[test]
fn an_adversary_still_gets_a_linear_number_of_comparisons() {
    // Sampled pivots cannot defend against the adversary; the medians of medians must.
    // With them the adversary gets at most 16.5 comparisons an element, whatever the length.
    for n in [100, 1000, size(10_000, 1000), size(100_000, 2000)] {
        for k in [n / 2, n / 10, n - 2] {
            let state = RefCell::new(Adversary {
                values: vec![Adversary::GAS; n],
                solid: 0,
                candidate: 0,
                comparisons: 0,
            });
            let mut v: Vec<usize> = (0..n).collect();
            let nth = *select_nth_by(&mut v, k, |a, b| state.borrow_mut().compare(*a, *b)).1;
            let s = state.borrow();
            let value = |id: usize| s.values[id];
            assert!(v[..k].iter().all(|x| value(*x) <= value(nth)));
            assert!(v[k + 1..].iter().all(|x| value(*x) >= value(nth)));
            println!(
                "n = {n}, k = {k}: {:.2} an element",
                s.comparisons as f64 / n as f64
            );
            assert!(
                s.comparisons <= 20 * n,
                "n = {n}, k = {k}: {} comparisons",
                s.comparisons
            );
        }
    }
}

#[test]
fn a_panicking_comparison_loses_no_element() {
    let mut state = 0xDEAD_BEEF_DEAD_BEEF;
    let n = size(500, 120);
    // A median takes at least n − 1 comparisons, so each of these is reached.
    for after in [0usize, 1, 5, 50, n / 2, n - 2, size(700, 100)] {
        let mut v: Vec<String> = (0..n)
            .map(|_| format!("{:04}", xorshift(&mut state) % 5000))
            .collect();
        let mut expected = v.clone();
        expected.sort();
        let calls = Cell::new(0usize);
        let result = catch_unwind(AssertUnwindSafe(|| {
            select_nth_by(&mut v, n / 2, |a, b| {
                calls.set(calls.get() + 1);
                if calls.get() > after {
                    panic!("the comparison panics");
                }
                a.cmp(b)
            });
        }));
        assert!(result.is_err());
        v.sort();
        assert_eq!(v, expected);
    }
}

#[test]
fn a_comparison_that_is_no_order_neither_panics_nor_loses_an_element() {
    let mut state = 0xBAD0_0BAD_0BAD_0BAD;
    for n in [2, 13, 100, size(3000, 300)] {
        for k in [0, n / 2, n - 1] {
            let mut v: Vec<usize> = (0..n).collect();
            let mut noise = xorshift(&mut state);
            select_nth_by(&mut v, k, |_, _| match xorshift(&mut noise) % 3 {
                0 => Ordering::Less,
                1 => Ordering::Equal,
                _ => Ordering::Greater,
            });
            v.sort_unstable();
            assert!(v.iter().copied().eq(0..n));
            // An order that says "less" of everything, and one that never does.
            let mut v: Vec<usize> = (0..n).collect();
            select_nth_by(&mut v, k, |_, _| Ordering::Less);
            select_nth_by(&mut v, k, |_, _| Ordering::Greater);
            v.sort_unstable();
            assert!(v.iter().copied().eq(0..n));
        }
    }
}
