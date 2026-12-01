// A section built without the others leaves unused the helpers that only they call; the whole
// library, `full`, is where unused code is reported.
#![cfg_attr(not(feature = "full"), allow(dead_code, unused_imports))]
// On docs.rs each item shows the feature that builds it.
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "hash")]
pub mod hash;
pub mod math;
#[cfg(feature = "sort")]
pub mod sort;

#[cfg(doctest)]
mod docs;
