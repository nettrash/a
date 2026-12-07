//! The x86-64 kernels of the products modulo a word, taken when the CPU has AVX2 and FMA: the
//! schoolbook sums of products of 32-bit residues on lanes of 64 bits, and the transforms on
//! lanes of `f64` ([`ntt`]).

use core::arch::x86_64::*;

pub(super) mod ntt;

/// Whether the CPU has AVX2 and FMA, which the kernels need: looked up once, by the standard
/// library.
#[inline]
pub(super) fn lanes() -> bool {
    !cfg!(a_baseline)
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
}

/// The zeros on each side of `b`.
pub(super) const PAD: usize = 16;

/// The longest operands taken.
pub(super) const MAX: usize = 128;

/// Sets `r` (`la + lb - 1` words) to the sums `Σ a_i b_(k-i)` of the 32-bit values, for `bp`
/// holding `b` at `PAD` with `PAD` zeros on each side, `lb <= MAX`, and sums that fit a word:
/// 16 coefficients of the product at a time, for each coefficient `a_i` the 16 coefficients of
/// `b` that land on them, `vpmuludq` by `a_i` and `vpaddq` into four vectors of four sums, as
/// the NEON kernel's `umlal`.
///
/// # Safety
///
/// The CPU must have AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn slide(r: &mut [u64], a: &[u32], bp: &[u64], lb: usize) {
    let la = a.len();
    let len = la + lb - 1;
    assert!(r.len() == len && bp.len() >= lb + 2 * PAD && la >= 1 && lb >= 1);
    let mut k0 = 0;
    while k0 < len {
        // SAFETY: the loads read bp[k0 + PAD - i .. k0 + PAD - i + 16] for i in ilo..ihi, where
        // k0 + PAD - i >= k0 + PAD - (k0 + 15) = PAD - 15 >= 1 and k0 + PAD - i + 16 <=
        // k0 + PAD - (k0 + 1 - lb) + 16 = lb + PAD + 15 < lb + 2 PAD, inside bp; the stores write
        // the 16 words of `out`.
        unsafe {
            let mut acc = [_mm256_setzero_si256(); 4];
            let ilo = (k0 + 1).saturating_sub(lb);
            let ihi = (k0 + 16).min(la);
            for i in ilo..ihi {
                let x = _mm256_set1_epi64x(i64::from(*a.get_unchecked(i)));
                let p = bp.as_ptr().add(k0 + PAD - i);
                for (t, s) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(p.add(4 * t).cast());
                    *s = _mm256_add_epi64(*s, _mm256_mul_epu32(w, x));
                }
            }
            let mut out = [0u64; 16];
            for (t, v) in acc.iter().enumerate() {
                _mm256_storeu_si256(out.as_mut_ptr().add(4 * t).cast(), *v);
            }
            let m = 16.min(len - k0);
            r[k0..k0 + m].copy_from_slice(&out[..m]);
        }
        k0 += 16;
    }
}
