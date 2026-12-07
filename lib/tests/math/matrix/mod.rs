mod basic;
mod common;
#[cfg(feature = "rational")]
mod dixon;
mod eigen;
#[cfg(feature = "rational")]
mod exact;
mod extremes;
mod factor;
mod factor_paths;
mod functions;
#[cfg(feature = "numbers")]
mod gf2;
mod hermitian;
mod kernels;
#[cfg(feature = "numbers")]
mod modp;
#[cfg(feature = "rational")]
mod multimodular;
mod nonsymmetric;
#[cfg(feature = "rational")]
mod normal;
mod product;
mod qr_paths;
#[cfg(feature = "rational")]
mod rational;
#[cfg(feature = "numbers")]
mod strassen;
mod svd;
mod svd_paths;
