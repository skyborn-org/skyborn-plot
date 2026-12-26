//! Deterministic SplitMix64 PRNG and coordinate hashing utilities.

/// Advance a SplitMix64 generator state and return the next pseudo-random `u64`.
#[inline(always)]
pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Return a uniform `f64` in `[0.0, 1.0)` from a SplitMix64 state.
#[inline(always)]
pub(crate) fn splitmix64_f64(state: &mut u64) -> f64 {
    const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
    ((splitmix64(state) >> 11) as f64) * INV_2_53
}

/// Compute a deterministic 64-bit hash key from point coordinates and seed.
#[inline(always)]
pub(crate) fn hash_point_seed(px: f64, py: f64, seed: u64) -> u64 {
    // Normalize -0.0 to +0.0 so numerically equal coordinates share a hash key.
    let bx = if px == 0.0 {
        0.0_f64.to_bits()
    } else {
        px.to_bits()
    };
    let by = if py == 0.0 {
        0.0_f64.to_bits()
    } else {
        py.to_bits()
    };
    let mut state = seed ^ bx.rotate_left(17) ^ by.rotate_left(41);
    splitmix64(&mut state)
}
