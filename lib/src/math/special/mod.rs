//! Special functions of `f32` and `f64` arguments, and of [`Complex`] ones for the gamma function,
//! its logarithm, the error functions and the Riemann zeta function.
//!
//! * The gamma family: [`gamma`], [`lgamma`] and [`lgamma_sign`], [`digamma`] and [`polygamma`],
//!   [`beta`] and [`lbeta`], the regularised incomplete gamma functions [`gamma_p`] and
//!   [`gamma_q`] and the regularised incomplete beta function [`beta_inc`] with their
//!   complements and inverses, and [`factorial`], [`binomial`] and [`pochhammer`] of floats.
//! * The error functions: [`erf`], [`erfc`], the scaled [`erfcx`], their inverses [`erf_inv`] and
//!   [`erfc_inv`], the Faddeeva function [`faddeeva`], the Fresnel integrals [`fresnel`] and
//!   Dawson's integral [`dawson`].
//! * The Bessel functions [`bessel_j`], [`bessel_y`], [`bessel_i`] and [`bessel_k`] of any real
//!   order, the scaled [`bessel_i_scaled`] and [`bessel_k_scaled`], the spherical
//!   [`sph_bessel_j`], [`sph_bessel_y`], [`sph_bessel_i`] and [`sph_bessel_k`], and the Airy
//!   functions [`airy_ai`] and [`airy_bi`] with their derivatives.
//! * The Riemann zeta function [`zeta`], the Hurwitz zeta function [`hurwitz_zeta`], the
//!   dilogarithm [`dilog`] and the polylogarithm [`polylog`]; both real branches of the Lambert W
//!   function, [`lambert_w0`] and [`lambert_wm1`]; and the exponential integrals [`expint_e1`],
//!   [`expint_ei`] and [`expint_en`].
//! * The complete and incomplete elliptic integrals [`ellip_k`], [`ellip_e`], [`ellip_pi`],
//!   [`ellip_f`], [`ellip_e_inc`] and [`ellip_pi_inc`] of the parameter `m = k²`, Carlson's
//!   symmetric integrals [`carlson_rf`], [`carlson_rd`], [`carlson_rj`] and [`carlson_rc`], and
//!   the Jacobi elliptic functions [`jacobi_elliptic`].
//! * The orthogonal polynomials of Legendre ([`legendre_p`], [`assoc_legendre_p`]), Hermite
//!   ([`hermite_h`], [`hermite_he`]), Laguerre ([`laguerre_l`], [`assoc_laguerre_l`]), Chebyshev
//!   ([`chebyshev_t`], [`chebyshev_u`]), Jacobi ([`jacobi_p`]) and Gegenbauer ([`gegenbauer_c`]).
//!
//! Every function is generic over the type of its arguments: [`Real`] (`f32` and `f64`), or
//! [`Scalar`] (also `Complex<f32>` and `Complex<f64>`) for the functions with complex arguments.
//! An `f32` argument is computed in `f64` and the result rounded once. Outside its domain a
//! function returns NaN, at a pole an infinity, and a NaN argument gives NaN.
//!
//! # Examples
//!
//! ```
//! use a::math::complex::Complex;
//! use a::math::special::{gamma, lgamma};
//!
//! assert!((gamma(5.0f64) - 24.0).abs() < 1e-13);
//! assert!((gamma(0.5f32) - core::f32::consts::PI.sqrt()).abs() < 1e-6);
//! assert!((lgamma(100.0f64) - 359.134_205_369_575_4).abs() < 1e-11);
//! let z = gamma(Complex::new(1.0f64, 1.0));
//! assert!((z.re - 0.498_015_668_118_356).abs() < 1e-14);
//! assert!((z.im + 0.154_949_828_301_810_7).abs() < 1e-14);
//! ```

/// Whether this copy of the areas is the one compiled for a fused multiply-add found at run
/// time (see `fused` below): here it is not.
const FUSED: bool = false;

/// Declares the function `name`, whose work is `kernel` beside it: an `#[inline(always)]`
/// function, as is all that it calls but other functions declared so and the rare paths. The
/// attributes are those of the function as it is compiled. In the second copy of the areas
/// ([`fused`]) the function is compiled for FMA; here it is the kernel and no more.
macro_rules! fma_fn {
    (
        $(#[$attr:meta])*
        $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $kernel:ident
    ) => {
        #[inline(always)]
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            $(#[$attr])*
            fn plain($($arg: $ty),*) $(-> $ret)? {
                $kernel($($arg),*)
            }
            plain($($arg),*)
        }
    };
}

/// Declares an entry point of the module `special::<path>` as [`fma_fn!`] does, its arguments
/// and result of types that the two copies of the areas share.
///
/// On x86-64 built without the `fma` target feature a fused multiply-add is a call into the
/// library, and the kernels take Dekker's product in its place; a processor that has the
/// instruction runs the second copy of the function instead ([`fused`]), which is compiled for
/// it, so that the choice costs one branch a call.
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma"), not(miri)))]
macro_rules! fma_entry {
    (
        $($seg:ident)::+,
        $(#[$attr:meta])*
        $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $kernel:ident
    ) => {
        #[inline(always)]
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            $(#[$attr])*
            fn plain($($arg: $ty),*) $(-> $ret)? {
                $kernel($($arg),*)
            }
            if $crate::math::special::fma_detected() {
                $crate::math::special::fused::$($seg)::+::$name($($arg),*)
            } else {
                plain($($arg),*)
            }
        }
    };
}

/// Elsewhere the one copy there is (on aarch64 it fuses already).
#[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"), not(miri))))]
macro_rules! fma_entry {
    (
        $($seg:ident)::+,
        $(#[$attr:meta])*
        $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $kernel:ident
    ) => {
        fma_fn!($(#[$attr])* $vis fn $name($($arg: $ty),*) $(-> $ret)? = $kernel);
    };
}

mod airy;
mod bessel;
pub(crate) mod dd;
mod elliptic;
pub(crate) mod erf;
mod expint;
pub(crate) mod gamma;
mod lambert;
mod orthopoly;
mod zeta;

/// The areas a second time, for x86-64 processors with FMA where the build does not assume it:
/// the same sources with `FUSED` set, so that every product's error and every fused term is one
/// `mul_add`, as on aarch64. A function of this copy is compiled for FMA where it is the kernel
/// of an `fma_fn!` (or inlined into one); the others would call the library for each
/// `mul_add`, so only the rare paths are left so.
///
/// Nothing here is reached but from the functions that `fma_entry!` declares in the first
/// copy, and there only where [`fma_detected`] said yes: that is what makes the calls of this copy's
/// `fused` functions sound.
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma"), not(miri)))]
// The files are loaded a second time on purpose: that is the copy.
#[allow(dead_code, unused_imports, unused_macros, clippy::duplicate_mod)]
#[path = "."]
mod fused {
    use super::{Real, Scalar, ep, sealed, via, via_f32};

    pub(crate) const FUSED: bool = true;

    /// In this copy a function declared so is its kernel compiled for FMA.
    macro_rules! fma_fn {
        (
            $(#[$attr:meta])*
            $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $kernel:ident
        ) => {
            #[inline(always)]
            $vis fn $name($($arg: $ty),*) $(-> $ret)? {
                $(#[$attr])*
                #[target_feature(enable = "fma")]
                fn fused($($arg: $ty),*) $(-> $ret)? {
                    $kernel($($arg),*)
                }
                // SAFETY: this copy runs only on a processor found to have FMA (see the module).
                unsafe { fused($($arg),*) }
            }
        };
    }

    /// And so is an entry point.
    macro_rules! fma_entry {
        (
            $($seg:ident)::+,
            $(#[$attr:meta])*
            $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $kernel:ident
        ) => {
            fma_fn!($(#[$attr])* $vis fn $name($($arg: $ty),*) $(-> $ret)? = $kernel);
        };
    }

    pub(crate) mod airy;
    pub(crate) mod bessel;
    pub(crate) mod dd;
    pub(crate) mod elliptic;
    pub(crate) mod erf;
    pub(crate) mod expint;
    pub(crate) mod gamma;
    pub(crate) mod lambert;
    pub(crate) mod orthopoly;
    pub(crate) mod zeta;
}

/// Whether the processor has FMA: looked up once, by the standard library. `--cfg a_baseline`
/// answers no.
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma"), not(miri)))]
#[inline(always)]
pub(crate) fn fma_detected() -> bool {
    !cfg!(a_baseline) && std::is_x86_feature_detected!("fma")
}

/// For the tests: the kernel of every entry point of the areas as the portable code has it,
/// beside its copy compiled for FMA.
#[doc(hidden)]
pub mod fma_testing {
    use super::Complex;

    /// A kernel, by its arguments and its result (`F` an `f64`, `N` a `u32`, `B` a `bool`,
    /// `C` a `Complex<f64>`; `F2` and `FF3` return two and three values).
    #[derive(Clone, Copy)]
    pub enum Kernel {
        F(fn(f64) -> f64),
        FF(fn(f64, f64) -> f64),
        FFF(fn(f64, f64, f64) -> f64),
        FFFF(fn(f64, f64, f64, f64) -> f64),
        NF(fn(u32, f64) -> f64),
        NNF(fn(u32, u32, f64) -> f64),
        NFF(fn(u32, f64, f64) -> f64),
        NFFF(fn(u32, f64, f64, f64) -> f64),
        FFB(fn(f64, f64, bool) -> f64),
        C(fn(Complex<f64>) -> Complex<f64>),
        F2(fn(f64) -> (f64, f64)),
        FF3(fn(f64, f64) -> (f64, f64, f64)),
    }

    /// An entry point: its path in `special`, its kernel in the portable copy, and the one of
    /// the copy compiled for FMA where that copy exists (x86-64 built without the `fma` target
    /// feature) and the processor has the instruction.
    pub struct Entry {
        pub name: &'static str,
        pub portable: Kernel,
        pub fused: Option<Kernel>,
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma"), not(miri)))]
    macro_rules! fused {
        ($shape:ident, $($seg:ident)::+, $name:ident) => {
            // The copy's functions are handed out only where they may run.
            super::fma_detected().then_some(Kernel::$shape(super::fused::$($seg)::+::$name))
        };
    }

    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"), not(miri))))]
    macro_rules! fused {
        ($shape:ident, $($seg:ident)::+, $name:ident) => {
            None
        };
    }

    macro_rules! entry {
        ($shape:ident, $($seg:ident)::+, $name:ident, $kernel:ident) => {
            Entry {
                name: concat!(stringify!($($seg)::+), "::", stringify!($name)),
                portable: Kernel::$shape(super::$($seg)::+::$kernel),
                fused: fused!($shape, $($seg)::+, $name),
            }
        };
    }

    /// Every entry point of the special functions.
    pub fn entries() -> Vec<Entry> {
        vec![
            entry!(F, airy, ai_f64, ai_f64_k),
            entry!(F, airy, ai_prime_f64, ai_prime_f64_k),
            entry!(F, airy, bi_f64, bi_f64_k),
            entry!(F, airy, bi_prime_f64, bi_prime_f64_k),
            entry!(FF, bessel, j_f64, j_f64_k),
            entry!(FF, bessel, j_f32, j_f32_k),
            entry!(FF, bessel, y_f64, y_f64_k),
            entry!(FF, bessel, y_f32, y_f32_k),
            entry!(FFB, bessel, i_f64, i_f64_k),
            entry!(FFB, bessel, k_f64, k_f64_k),
            entry!(NF, bessel::sph, sph_j, sph_j_k),
            entry!(NF, bessel::sph, sph_y, sph_y_k),
            entry!(NF, bessel::sph, sph_i, sph_i_k),
            entry!(NF, bessel::sph, sph_k, sph_k_k),
            entry!(FF3, elliptic::jacobi, jacobi_f64, jacobi_f64_k),
            entry!(F, elliptic, ellip_k_f64, ellip_k_f64_k),
            entry!(F, elliptic, ellip_e_f64, ellip_e_f64_k),
            entry!(FF, elliptic, ellip_f_f64, ellip_f_f64_k),
            entry!(FF, elliptic, ellip_e_inc_f64, ellip_e_inc_f64_k),
            entry!(FF, elliptic, ellip_pi_f64, ellip_pi_f64_k),
            entry!(FFF, elliptic, ellip_pi_inc_f64, ellip_pi_inc_f64_k),
            entry!(FFF, elliptic, carlson_rf_f64, carlson_rf_f64_k),
            entry!(FFF, elliptic, carlson_rd_f64, carlson_rd_f64_k),
            entry!(FFFF, elliptic, carlson_rj_f64, carlson_rj_f64_k),
            entry!(FF, elliptic, carlson_rc_f64, carlson_rc_f64_k),
            entry!(C, erf::complex, faddeeva_c64, faddeeva_c64_k),
            entry!(C, erf::complex, erf_c64, erf_c64_k),
            entry!(C, erf::complex, erfc_c64, erfc_c64_k),
            entry!(C, erf::complex, erfcx_c64, erfcx_c64_k),
            entry!(F, erf, erf_f64, erf_f64_k),
            entry!(F, erf, erf_f32, erf_f32_k),
            entry!(F, erf, erfc_f64, erfc_f64_k),
            entry!(F, erf, erfcx_f64, erfcx_f64_k),
            entry!(F, erf, erf_inv_f64, erf_inv_f64_k),
            entry!(F, erf, erfc_inv_f64, erfc_inv_f64_k),
            entry!(F, erf, dawson_f64, dawson_f64_k),
            entry!(F2, erf, fresnel_f64, fresnel_f64_k),
            entry!(F, expint, e1_f64, e1_f64_k),
            entry!(F, expint, ei_f64, ei_f64_k),
            entry!(F, expint, ei_f32, ei_f32_k),
            entry!(NF, expint, en_any_f64, en_any_f64_k),
            entry!(FF, gamma::beta, beta_f64, beta_f64_k),
            entry!(FF, gamma::beta, lbeta_f64, lbeta_f64_k),
            entry!(F, gamma::beta, factorial_f64, factorial_f64_k),
            entry!(FF, gamma::beta, binomial_f64, binomial_f64_k),
            entry!(FF, gamma::beta, pochhammer_f64, pochhammer_f64_k),
            entry!(C, gamma::cplx, lgamma_c64, lgamma_c64_k),
            entry!(C, gamma::cplx, gamma_c64, gamma_c64_k),
            entry!(FFF, gamma::ibeta, beta_inc_f64, beta_inc_f64_k),
            entry!(FFF, gamma::ibeta, beta_inc_c_f64, beta_inc_c_f64_k),
            entry!(FFF, gamma::ibeta, beta_inc_inv_f64, beta_inc_inv_f64_k),
            entry!(FFF, gamma::ibeta, beta_inc_c_inv_f64, beta_inc_c_inv_f64_k),
            entry!(FF, gamma::igamma, gamma_p_f64, gamma_p_f64_k),
            entry!(FF, gamma::igamma, gamma_q_f64, gamma_q_f64_k),
            entry!(FF, gamma::igamma, gamma_p_inv_f64, gamma_p_inv_f64_k),
            entry!(FF, gamma::igamma, gamma_q_inv_f64, gamma_q_inv_f64_k),
            entry!(F, gamma::psi, digamma_f32, digamma_f32_k),
            entry!(F, gamma::psi, digamma_f64, digamma_f64_k),
            entry!(NF, gamma::psi, polygamma_f64, polygamma_f64_k),
            entry!(F, gamma::real, gamma_f64, gamma_f64_k),
            entry!(F, gamma::real, lgamma_f64, lgamma_f64_k),
            entry!(F, lambert, w0_f64, w0_f64_k),
            entry!(F, lambert, w0_f32, w0_f32_k),
            entry!(F, lambert, wm1_f64, wm1_f64_k),
            entry!(NF, orthopoly, legendre_f64, legendre_f64_k),
            entry!(NNF, orthopoly, assoc_legendre_f64, assoc_legendre_f64_k),
            entry!(NF, orthopoly, hermite_h_f64, hermite_h_f64_k),
            entry!(NF, orthopoly, hermite_he_f64, hermite_he_f64_k),
            entry!(NF, orthopoly, laguerre_f64, laguerre_f64_k),
            entry!(NFF, orthopoly, assoc_laguerre_f64, assoc_laguerre_f64_k),
            entry!(NF, orthopoly, chebyshev_t_f64, chebyshev_t_f64_k),
            entry!(NF, orthopoly, chebyshev_u_f64, chebyshev_u_f64_k),
            entry!(NFFF, orthopoly, jacobi_p_f64, jacobi_p_f64_k),
            entry!(NFF, orthopoly, gegenbauer_f64, gegenbauer_f64_k),
            entry!(C, zeta::complex, zeta_c64, zeta_c64_k),
            entry!(FF, zeta::hurwitz, hurwitz_f64, hurwitz_f64_k),
            entry!(F, zeta::polylog, dilog_f64, dilog_f64_k),
            entry!(FF, zeta::polylog, polylog_real, polylog_real_k),
            entry!(F, zeta::real, zeta_f64, zeta_f64_k),
        ]
    }
}

use crate::math::complex::{Complex, Float};

pub use airy::{airy_ai, airy_ai_prime, airy_bi, airy_bi_prime};
pub use bessel::{
    bessel_i, bessel_i_scaled, bessel_j, bessel_k, bessel_k_scaled, bessel_y, sph_bessel_i,
    sph_bessel_j, sph_bessel_k, sph_bessel_y,
};
pub use elliptic::{
    carlson_rc, carlson_rd, carlson_rf, carlson_rj, ellip_e, ellip_e_inc, ellip_f, ellip_k,
    ellip_pi, ellip_pi_inc, jacobi_elliptic,
};
pub use erf::{dawson, erf_inv, erfc_inv, faddeeva, fresnel};
pub use expint::{expint_e1, expint_ei, expint_en};
pub use gamma::{
    beta, beta_inc, beta_inc_c, beta_inc_c_inv, beta_inc_inv, binomial, digamma, factorial,
    gamma_p, gamma_p_inv, gamma_q, gamma_q_inv, lbeta, lgamma_sign, pochhammer, polygamma,
};
pub use lambert::{lambert_w0, lambert_wm1};
pub use orthopoly::{
    assoc_laguerre_l, assoc_legendre_p, chebyshev_t, chebyshev_u, gegenbauer_c, hermite_h,
    hermite_he, jacobi_p, laguerre_l, legendre_p,
};
pub use zeta::{dilog, hurwitz_zeta, polylog};

pub(crate) mod sealed {
    use crate::math::complex::Complex;

    pub trait Real {
        /// Whether the type is `f32` (whose forms may take kernels of `f32` grade, computed in
        /// `f64` to well past an `f32`'s precision and rounded once).
        const F32: bool;
    }
    impl Real for f32 {
        const F32: bool = true;
    }
    impl Real for f64 {
        const F32: bool = false;
    }

    /// The functions of [`super::Scalar`], each type's own.
    pub trait Scalar: Copy {
        fn gamma(self) -> Self;
        fn lgamma(self) -> Self;
        fn erf(self) -> Self;
        fn erfc(self) -> Self;
        fn erfcx(self) -> Self;
        fn zeta(self) -> Self;
    }

    // `f32` through `f64`, `Complex<f32>` through `Complex<f64>`.
    macro_rules! through {
        ($($f:ident),*) => {
            impl Scalar for f64 {
                $(#[inline] fn $f(self) -> f64 { super::ep::$f::real(self) })*
            }
            impl Scalar for f32 {
                $(#[inline] fn $f(self) -> f32 { super::ep::$f::real32(self as f64) as f32 })*
            }
            impl Scalar for Complex<f64> {
                $(#[inline] fn $f(self) -> Complex<f64> { super::ep::$f::complex(self) })*
            }
            impl Scalar for Complex<f32> {
                $(#[inline] fn $f(self) -> Complex<f32> {
                    let z = super::ep::$f::complex(Complex::new(self.re as f64, self.im as f64));
                    Complex::new(z.re as f32, z.im as f32)
                })*
            }
        };
    }
    through!(gamma, lgamma, erf, erfc, erfcx, zeta);
}

/// `f32` or `f64`: the type of the arguments of every special function.
pub trait Real: Float + sealed::Real {}
impl Real for f32 {}
impl Real for f64 {}

/// `f32`, `f64`, `Complex<f32>` or `Complex<f64>`: the arguments of [`gamma`], [`lgamma`],
/// [`erf`], [`erfc`], [`erfcx`] and [`zeta`].
pub trait Scalar: sealed::Scalar {}
impl Scalar for f32 {}
impl Scalar for f64 {}
impl Scalar for Complex<f32> {}
impl Scalar for Complex<f64> {}

/// A real function of `f64` and its `f32` form through it.
#[inline]
pub(crate) fn via<T: Real>(x: T, f: impl FnOnce(f64) -> f64) -> T {
    T::from_f64(f(x.to_f64()))
}

/// A real function of `f64` and its `f32` form through `g`, a kernel of `f32` grade (in `f64`,
/// rounded once to the `f32`).
#[inline]
pub(crate) fn via_f32<T: Real>(x: T, f: impl FnOnce(f64) -> f64, g: impl FnOnce(f64) -> f64) -> T {
    let x = x.to_f64();
    T::from_f64(if <T as sealed::Real>::F32 { g(x) } else { f(x) })
}

// The internal entry points of the functions of `Scalar`, by area: `ep::<name>::real` of an
// `f64` and `ep::<name>::complex` of a `Complex<f64>`.
mod ep {
    macro_rules! entry {
        ($($name:ident: $area:ident::$real:ident, $real32:ident, $complex:ident;)*) => {$(
            pub(crate) mod $name {
                pub(crate) use crate::math::special::$area::{
                    $complex as complex, $real as real, $real32 as real32,
                };
            }
        )*};
    }
    // `real32` is the kernel of the `f32` form (of `f32` grade, or the `f64` one).
    entry! {
        gamma: gamma::gamma_f64, gamma_f64, gamma_c64;
        lgamma: gamma::lgamma_f64, lgamma_f64, lgamma_c64;
        erf: erf::erf_f64, erf_f32, erf_c64;
        erfc: erf::erfc_f64, erfc_f64, erfc_c64;
        erfcx: erf::erfcx_f64, erfcx_f64, erfcx_c64;
        zeta: zeta::zeta_f64, zeta_f64, zeta_c64;
    }
}

/// The gamma function `Γ(x) = ∫₀^∞ t^(x−1) e^(−t) dt`, continued to the whole plane but the poles
/// `0, −1, −2, …` (±∞ at `±0`, NaN at the negative integers).
#[inline]
pub fn gamma<T: Scalar>(x: T) -> T {
    x.gamma()
}

/// The logarithm of the gamma function: of a real `x`, `ln |Γ(x)|` (its sign is
/// [`lgamma_sign`]'s); of a complex `z`, the principal branch `ln Γ(z)`, analytic in the plane cut
/// along the negative real axis and real on the positive one (SciPy's `loggamma`).
#[inline]
pub fn lgamma<T: Scalar>(x: T) -> T {
    x.lgamma()
}

/// The error function `erf(x) = 2/√π ∫₀^x e^(−t²) dt`.
#[inline]
pub fn erf<T: Scalar>(x: T) -> T {
    x.erf()
}

/// The complementary error function `erfc(x) = 1 − erf(x)`, without the cancellation.
#[inline]
pub fn erfc<T: Scalar>(x: T) -> T {
    x.erfc()
}

/// The scaled complementary error function `erfcx(x) = e^(x²) erfc(x)`.
#[inline]
pub fn erfcx<T: Scalar>(x: T) -> T {
    x.erfcx()
}

/// The Riemann zeta function `ζ(s) = Σ n^(−s)`, continued to the plane but its pole at `s = 1`.
#[inline]
pub fn zeta<T: Scalar>(s: T) -> T {
    s.zeta()
}
