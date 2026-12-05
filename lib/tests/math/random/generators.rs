//! The generators against the vectors of their references: the authors' code for SplitMix64 and
//! xoshiro256**, NumPy 2.3's `PCG64` (its raw state set to that of PCG's own seeding), the
//! known-answer file of Random123 for Philox4x32-10, and for the jumps of xoshiro256** the powers
//! of its transition matrix over GF(2), computed apart.

use a::math::random::{Pcg64, Philox4x32, Rng, SplitMix64, Xoshiro256};

fn take<R: Rng>(rng: &mut R, n: usize) -> Vec<u64> {
    (0..n).map(|_| rng.next_u64()).collect()
}

#[test]
fn splitmix64_gives_the_reference_stream() {
    assert_eq!(
        take(&mut SplitMix64::new(1234567), 5),
        [
            6457827717110365317,
            3203168211198807973,
            9817491932198370423,
            4593380528125082431,
            16408922859458223821
        ]
    );
    assert_eq!(
        take(&mut SplitMix64::new(0), 3),
        [
            16294208416658607535,
            7960286522194355700,
            487617019471545679
        ]
    );
}

#[test]
fn xoshiro256_gives_the_reference_stream() {
    let mut rng = Xoshiro256::from_state([1, 2, 3, 4]).unwrap();
    assert_eq!(
        take(&mut rng, 4),
        [11520, 0, 1509978240, 1215971899390074240]
    );
}

#[test]
fn xoshiro256_is_seeded_through_splitmix64() {
    for seed in [0, 1, 42, u64::MAX] {
        let mut sm = SplitMix64::new(seed);
        let state = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        assert_eq!(Xoshiro256::new(seed).state(), state);
        assert_eq!(
            Xoshiro256::from_state(state).unwrap(),
            Xoshiro256::new(seed)
        );
    }
    assert!(Xoshiro256::from_state([0; 4]).is_none());
}

#[test]
fn xoshiro256_jumps_are_the_powers_of_the_step() {
    let mut rng = Xoshiro256::from_state([1, 2, 3, 4]).unwrap();
    rng.jump();
    assert_eq!(
        rng.state(),
        [
            0x8c7a153956b5f3d1,
            0x701f1a713401d85e,
            0x6527f66a65469085,
            0x8386b786c4408050
        ]
    );
    let mut rng = Xoshiro256::from_state([1, 2, 3, 4]).unwrap();
    rng.long_jump();
    assert_eq!(
        rng.state(),
        [
            0x096a8eb71295a400,
            0xdbf84991e50f4516,
            0x534ee745810d2a0e,
            0x31655ca1a2215bf1
        ]
    );
    // A jump and a step commute.
    let mut a = Xoshiro256::new(5);
    let mut b = a.clone();
    a.jump();
    a.next_u64();
    b.next_u64();
    b.jump();
    assert_eq!(a, b);
}

#[test]
fn pcg64_gives_numpys_stream() {
    let cases: [(u128, u128, u128, u128, [u64; 4]); 3] = [
        (
            42,
            54,
            0xde2bce05be013be3d3f6c45a41e54320,
            0x6d,
            [
                0x86b1da1d72062b68,
                0x1304aa46c9853d39,
                0xa3670e9e0dd50358,
                0xf9090e529a7dae00,
            ],
        ),
        (
            0,
            0,
            0x2360ed051fc65da44385df649fccf646,
            0x1,
            [
                0xd4feb4e5a4bcfe09,
                0xe85a7fe071b026e6,
                0x3a5b9037fe928c11,
                0x7b044380d100f216,
            ],
        ),
        (
            0x0123456789abcdeffedcba9876543210,
            0xdeadbeefcafebabe0011223344556677,
            0x6afa9ad39e00ed834ab05859e0a291aa,
            0xbd5b7ddf95fd757c0022446688aaccef,
            [
                0x6177200edaf03f71,
                0x1ac8f0070524bdeb,
                0x84a279321ab8fd26,
                0xea93eec7d195bf5f,
            ],
        ),
    ];
    for (state, stream, raw_state, raw_increment, expected) in cases {
        let mut rng = Pcg64::from_state(state, stream);
        assert_eq!(rng.raw(), (raw_state, raw_increment));
        assert_eq!(Pcg64::from_raw(raw_state, raw_increment), rng);
        assert_eq!(take(&mut rng, 4), expected);
    }
}

#[test]
fn pcg64_advances_as_numpy_does() {
    let mut rng = Pcg64::from_state(42, 54);
    rng.advance(1_000_000_000_000_000_000_000_000_000_000);
    assert_eq!(
        take(&mut rng, 4),
        [
            0x2a8532fd06648465,
            0x91aa8950cc45df7d,
            0x28908696e87a4233,
            0xbc166515042c352b
        ]
    );
    // Five steps back: 2^128 − 5 ahead.
    let mut rng = Pcg64::from_state(42, 54);
    rng.advance(5u128.wrapping_neg());
    assert_eq!(
        take(&mut rng, 4),
        [
            0x7c2b187ad67906cd,
            0x19b8b5cfd0ef8dd1,
            0xac3ed19c9df52abd,
            0x97
        ]
    );
    // An advance is that many steps, and one back undoes it.
    let mut stepped = Pcg64::new(11);
    let mut jumped = stepped.clone();
    for _ in 0..1000 {
        stepped.next_u64();
    }
    jumped.advance(1000);
    assert_eq!(stepped, jumped);
    jumped.advance(1000u128.wrapping_neg());
    assert_eq!(jumped, Pcg64::new(11));
    jumped.advance(0);
    assert_eq!(jumped, Pcg64::new(11));
}

#[test]
fn pcg64_streams_differ() {
    let a = take(&mut Pcg64::from_state(1, 1), 8);
    let b = take(&mut Pcg64::from_state(1, 2), 8);
    assert!(a.iter().zip(&b).all(|(x, y)| x != y));
    // The top bit of the stream does not count.
    assert_eq!(Pcg64::from_state(1, 2), Pcg64::from_state(1, 2 | 1 << 127));
}

#[test]
fn philox4x32_passes_the_known_answers() {
    assert_eq!(
        Philox4x32::block([0, 0], 0),
        [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
    );
    assert_eq!(
        Philox4x32::block([u32::MAX, u32::MAX], u128::MAX),
        [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
    );
    // The digits of π: the counter 243f6a88 85a308d3 13198a2e 03707344, the key a4093822
    // 299f31d0.
    let counter = 0x243f6a88u128 | 0x85a308d3 << 32 | 0x13198a2e << 64 | 0x03707344 << 96;
    assert_eq!(
        Philox4x32::block([0xa4093822, 0x299f31d0], counter),
        [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
    );
}

#[test]
fn philox4x32_streams_its_blocks_in_order() {
    let seed = 0x0123_4567_89ab_cdef;
    let key = [0x89ab_cdef, 0x0123_4567];
    let mut rng = Philox4x32::new(seed);
    assert_eq!(rng, Philox4x32::from_key(key));
    for counter in 0..5u128 {
        let block = Philox4x32::block(key, counter);
        assert_eq!(rng.counter(), counter);
        assert_eq!(rng.next_u64(), (block[1] as u64) << 32 | block[0] as u64);
        assert_eq!(rng.next_u32(), block[2]);
        assert_eq!(rng.next_u32(), block[3]);
    }
    // A 64-bit word may straddle two blocks.
    let mut rng = Philox4x32::new(seed);
    for _ in 0..3 {
        rng.next_u32();
    }
    let (first, second) = (Philox4x32::block(key, 0), Philox4x32::block(key, 1));
    assert_eq!(rng.next_u64(), (second[0] as u64) << 32 | first[3] as u64);
}

#[test]
fn philox4x32_seeks_and_splits_into_streams() {
    let mut rng = Philox4x32::new(9);
    let head = take(&mut rng, 20);
    let mut again = Philox4x32::new(9);
    again.seek(3);
    // Block 3 starts at the 7th 64-bit word.
    assert_eq!(take(&mut again, 4), head[6..10]);
    let mut stream = Philox4x32::with_stream(9, 2);
    assert_eq!(stream.counter(), 2u128 << 64);
    let mut sought = Philox4x32::new(9);
    sought.seek(2u128 << 64);
    assert_eq!(take(&mut stream, 4), take(&mut sought, 4));
    // The counter wraps at 2^128.
    let mut last = Philox4x32::new(9);
    last.seek(u128::MAX);
    take(&mut last, 2);
    assert_eq!(last.counter(), 0);
    assert_eq!(take(&mut last, 2), head[..2]);
}

#[test]
fn different_seeds_give_different_streams() {
    for seed in 0..64u64 {
        assert_ne!(
            take(&mut Xoshiro256::new(seed), 4),
            take(&mut Xoshiro256::new(seed + 1), 4)
        );
        assert_ne!(
            take(&mut Pcg64::new(seed), 4),
            take(&mut Pcg64::new(seed + 1), 4)
        );
        assert_ne!(
            take(&mut Philox4x32::new(seed), 4),
            take(&mut Philox4x32::new(seed + 1), 4)
        );
        assert_ne!(
            take(&mut SplitMix64::new(seed), 4),
            take(&mut SplitMix64::new(seed + 1), 4)
        );
    }
}

/// The streams of a seed, pinned: a change of seeding or of a generator is a change of every
/// result a caller reproduces by seed, and has to be seen here.
#[test]
fn the_streams_of_a_seed_are_pinned() {
    assert_eq!(take(&mut Xoshiro256::new(42), 2), PINNED_XOSHIRO);
    assert_eq!(take(&mut Pcg64::new(42), 2), PINNED_PCG);
    assert_eq!(take(&mut Philox4x32::new(42), 2), PINNED_PHILOX);
}

const PINNED_XOSHIRO: [u64; 2] = [1546998764402558742, 6990951692964543102];
const PINNED_PCG: [u64; 2] = [14521027216680878879, 18222601322544828755];
const PINNED_PHILOX: [u64; 2] = [8643895580192075859, 6287785766076502189];
