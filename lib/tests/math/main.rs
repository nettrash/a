// The tests of a section are built with its feature; one built without the others leaves unused
// the helpers that only their tests call.
#![cfg_attr(not(feature = "full"), allow(dead_code, unused_imports))]

mod allocations;
mod complex;
#[cfg(feature = "dual")]
mod dual;
#[cfg(feature = "ec")]
mod ec;
#[cfg(feature = "fft")]
mod fft;
#[cfg(feature = "field")]
mod field;
#[cfg(feature = "float")]
mod float;
#[cfg(feature = "lattice")]
mod lattice;
#[cfg(feature = "matrix")]
mod matrix;
#[cfg(feature = "mpoly")]
mod mpoly;
#[cfg(feature = "numbers")]
mod numbers;
#[cfg(feature = "numerics")]
mod numerics;
#[cfg(feature = "pairing")]
mod pairing;
#[cfg(feature = "poly")]
mod poly;
#[cfg(feature = "quaternion")]
mod quaternion;
#[cfg(feature = "random")]
mod random;
#[cfg(feature = "rational")]
mod rational;
#[cfg(feature = "sparse")]
mod sparse;
#[cfg(feature = "special")]
mod special;
#[cfg(feature = "stats")]
mod stats;
#[cfg(feature = "uint")]
mod uint;
