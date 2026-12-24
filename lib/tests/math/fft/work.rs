//! The working memory a thread keeps between calls: the results are the same bits whatever the
//! calls before left in it, and the real transform of several long sequences is that of each.

use super::common::*;
use a::math::complex::Complex;
use a::math::fft::{
    Dct, DctKind, Fft, Fft2, FftFloat, RealFft, circular_convolve, convolve, correlate,
};

fn parts<T: FftFloat>(v: &[Complex<T>]) -> Vec<u64> {
    v.iter()
        .flat_map(|z| [z.re.to_f64().to_bits(), z.im.to_f64().to_bits()])
        .collect()
}

fn reals<T: FftFloat>(v: &[T]) -> Vec<u64> {
    v.iter().map(|x| x.to_f64().to_bits()).collect()
}

/// Every allocating entry point on lengths past the stack's working memory, of each algorithm.
fn everything<T>(seed: u64) -> Vec<u64>
where
    T: FftFloat + a::math::fft::Sample,
    Complex<T>: a::math::fft::Sample,
{
    let lengths: &[usize] = if cfg!(miri) {
        &[600, 1031]
    } else {
        &[600, 1024, 1031, 3000, 4096, 6007, 20_000]
    };
    let mut rng = Rng(seed);
    let mut out = Vec::new();
    for &n in lengths {
        let fft = Fft::<T>::new(n);
        let x = rng.complexes::<T>(n);
        let mut y = x.clone();
        fft.forward(&mut y);
        out.extend(parts(&y));
        fft.inverse(&mut y);
        out.extend(parts(&y));
        fft.forward_to(&x, &mut y);
        out.extend(parts(&y));
        let two = rng.complexes::<T>(2 * n);
        let mut y2 = two.clone();
        fft.inverse_to(&two, &mut y2);
        out.extend(parts(&y2));

        let real = RealFft::<T>::new(n);
        let r = rng.reals::<T>(3 * n);
        let mut spec = vec![Complex::ZERO; 3 * real.spectrum_len()];
        real.forward(&r, &mut spec);
        out.extend(parts(&spec));
        let mut back = vec![T::ZERO; 3 * n];
        real.inverse(&spec, &mut back);
        out.extend(reals(&back));

        let dct = Dct::<T>::new(n, DctKind::II);
        let mut d = rng.reals::<T>(n);
        dct.transform(&mut d);
        out.extend(reals(&d));

        let (a, b) = (rng.reals::<T>(n), rng.reals::<T>(n / 3 + 1));
        out.extend(reals(&convolve(&a, &b)));
        out.extend(reals(&correlate(&a, &b)));
        out.extend(reals(&circular_convolve(&a, &a)));
        let (a, b) = (rng.complexes::<T>(n), rng.complexes::<T>(n / 2 + 1));
        out.extend(parts(&convolve(&a, &b)));
        out.extend(parts(&circular_convolve(&a, &a)));
    }
    let (rows, cols) = if cfg!(miri) { (8, 80) } else { (48, 100) };
    let grid = Fft2::<T>::new(rows, cols);
    let mut g = rng.complexes::<T>(rows * cols);
    grid.forward(&mut g);
    out.extend(parts(&g));
    out
}

#[test]
fn results_do_not_depend_on_the_memory_kept_by_the_thread() {
    // Each on a thread of its own: the first with nothing kept, the second after calls of other
    // types, lengths and values have left theirs in the buffers.
    let clean = std::thread::spawn(|| (everything::<f64>(71), everything::<f32>(72)))
        .join()
        .unwrap();
    let dirty = std::thread::spawn(|| {
        let _ = everything::<f32>(73);
        let first = everything::<f64>(71);
        let _ = everything::<f64>(74);
        let second = everything::<f32>(72);
        // And again, over its own leavings.
        assert_eq!(everything::<f64>(71), first);
        (first, second)
    })
    .join()
    .unwrap();
    assert!(clean.0 == dirty.0, "f64 differs after other calls");
    assert!(clean.1 == dirty.1, "f32 differs after other calls");
}

#[test]
fn real_transform_of_long_sequences_together_is_that_of_each() {
    let lengths: &[usize] = if cfg!(miri) {
        &[4098]
    } else {
        &[4098, 4100, 8192, 10_000, 12_288, 30_030]
    };
    for &n in lengths {
        for runs in [2usize, 3] {
            let mut rng = Rng(n as u64 + runs as u64);
            let fft = RealFft::<f64>::new(n);
            let h = fft.spectrum_len();
            let x = rng.reals::<f64>(runs * n);
            let mut together = vec![Complex::ZERO; runs * h];
            fft.forward(&x, &mut together);
            for r in 0..runs {
                let mut one = vec![Complex::ZERO; h];
                fft.forward(&x[r * n..(r + 1) * n], &mut one);
                assert!(
                    parts(&one) == parts(&together[r * h..(r + 1) * h]),
                    "n = {n}, run {r} of {runs}"
                );
            }
            let single = RealFft::<f32>::new(n);
            let x = rng.reals::<f32>(runs * n);
            let mut together = vec![Complex::ZERO; runs * h];
            single.forward(&x, &mut together);
            for r in 0..runs {
                let mut one = vec![Complex::ZERO; h];
                single.forward(&x[r * n..(r + 1) * n], &mut one);
                assert!(
                    parts(&one) == parts(&together[r * h..(r + 1) * h]),
                    "f32, n = {n}, run {r} of {runs}"
                );
            }
        }
    }
}

#[test]
fn threads_share_nothing() {
    // Each thread has its own buffers: the same work on several at once gives the same bits.
    let want = everything::<f64>(75);
    let threads: Vec<_> = (0..if cfg!(miri) { 2 } else { 6 })
        .map(|_| std::thread::spawn(|| everything::<f64>(75)))
        .collect();
    for t in threads {
        assert!(t.join().unwrap() == want);
    }
}
