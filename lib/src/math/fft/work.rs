//! The working memory a thread keeps between calls.
//!
//! A transform without the caller's scratch, and a convolution, need buffers of about the size of
//! their data. Taken from the allocator at every call, those cost more than the arithmetic once
//! they are large: glibc gives a freed block of 128 KiB or more at the top of the heap back to the
//! system, and the next call faults every page of it in again (measured on x86-64 Linux: a
//! circular convolution of 4,096 complex values took 3.4 transforms' time with its buffers kept
//! and over 10 without). So each thread keeps the buffer of its last call, in two slots, one for
//! the transforms and one for the convolutions that call them, of at most [`KEEP`] words each: a
//! larger one is allocated, used and dropped as before.
//!
//! The memory is handed out as it was left by the call before: every user writes a value before
//! reading it, as the `_with_scratch` methods must with a caller's scratch.

use std::cell::Cell;

/// The most 64-bit words of a buffer kept by a thread between calls: 32 MiB a slot.
pub(crate) const KEEP: usize = 1 << 22;

/// The slot of the transforms' working memory.
pub(crate) const TRANSFORM: usize = 0;

/// The slot of the convolutions' buffers, held while they call the transforms.
pub(crate) const CONVOLUTION: usize = 1;

thread_local! {
    /// The buffers of the last calls of this thread, each empty while a call has it.
    static KEPT: [Cell<Vec<u64>>; 2] = const { [Cell::new(Vec::new()), Cell::new(Vec::new())] };
}

/// Calls `f` with `words` 64-bit words of initialised working memory of arbitrary contents: the
/// thread's kept buffer of the slot, grown when it is too short (and then zeroed). A call made
/// while the slot is taken, or while the thread is being torn down, gets a buffer of its own.
pub(crate) fn with_kept<R>(slot: usize, words: usize, f: impl FnOnce(&mut [u64]) -> R) -> R {
    let mut v = KEPT
        .try_with(|k| k[slot].take())
        .unwrap_or_else(|_| Vec::new());
    if v.len() < words {
        // The old buffer is dropped first: the two are never held together.
        drop(v);
        v = vec![0u64; words];
    }
    let r = f(&mut v[..words]);
    if v.len() <= KEEP {
        // A buffer put here by a nested call is replaced, and dropped.
        let _ = KEPT.try_with(|k| k[slot].set(v));
    }
    r
}

/// The words that hold `len` values of `S`: whole cache lines of 64 bytes, so that the buffers
/// carved one after the other from a block share none.
#[inline]
pub(crate) fn words<S>(len: usize) -> usize {
    (len * size_of::<S>()).div_ceil(64) * 8
}

/// The first `len` values of `S` in `w`, and the words after them.
///
/// # Safety
/// `S` is `f32`, `f64` or a `Complex` of one of them: no padding, every bit pattern a value, an
/// alignment of at most 8.
#[inline]
pub(crate) unsafe fn carve<S>(w: &mut [u64], len: usize) -> (&mut [S], &mut [u64]) {
    debug_assert!(align_of::<S>() <= 8);
    let (head, rest) = w.split_at_mut(words::<S>(len));
    // SAFETY: `head` holds at least `len·size_of::<S>()` initialised bytes aligned to 8, and by
    // the caller's contract any of them are values of `S`; the borrow is that of `head`.
    (
        unsafe { core::slice::from_raw_parts_mut(head.as_mut_ptr().cast::<S>(), len) },
        rest,
    )
}
