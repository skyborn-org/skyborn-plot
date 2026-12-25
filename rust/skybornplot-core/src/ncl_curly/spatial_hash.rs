//! Shared flat-grid + open-addressing overflow spatial hash primitives.

use super::NclCurlyError;

pub(crate) const EMPTY: u32 = u32::MAX;
pub(super) const MAX_FLAT_GRID_SIDE: usize = 256;
pub(super) const SQRT_3_OVER_2: f64 = 0.866_025_403_784_438_6;

#[inline]
pub(super) fn validate_viewport_bounds(
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
) -> Result<(), NclCurlyError> {
    if !viewport_x0.is_finite() || !viewport_y0.is_finite() {
        return Err(NclCurlyError::new(
            "viewport_x0 and viewport_y0 must be finite",
        ));
    }
    if !viewport_width.is_finite() || viewport_width <= 0.0 {
        return Err(NclCurlyError::new(
            "viewport_width must be finite and positive",
        ));
    }
    if !viewport_height.is_finite() || viewport_height <= 0.0 {
        return Err(NclCurlyError::new(
            "viewport_height must be finite and positive",
        ));
    }
    Ok(())
}

#[inline]
pub(crate) fn normalize_viewport_dims(viewport_width: f64, viewport_height: f64) -> (f64, f64) {
    let width = if viewport_width > 1.0 {
        viewport_width
    } else {
        1.0
    };
    let height = if viewport_height > 1.0 {
        viewport_height
    } else {
        1.0
    };
    (width, height)
}

/// Return inverse viewport scale factors `(inv_x, inv_y)`.
///
/// When `isotropic` is `true`, both axes share `1.0 / max(width, height)` so
/// Euclidean distances remain circular in physical display pixels while keeping
/// all in-viewport points within `[0, 1] x [0, 1]`. When `false`, each axis is
/// scaled independently by `1.0 / width` and `1.0 / height` (legacy behavior).
#[inline]
pub(super) fn viewport_inv_scales(
    viewport_width: f64,
    viewport_height: f64,
    isotropic: bool,
) -> (f64, f64) {
    let (width, height) = normalize_viewport_dims(viewport_width, viewport_height);
    if isotropic {
        let inv_span = 1.0 / width.max(height);
        (inv_span, inv_span)
    } else {
        (1.0 / width, 1.0 / height)
    }
}

/// Advance a SplitMix64 generator state and return the next pseudo-random `u64`.
#[inline(always)]
pub(super) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Return a uniform `f64` in `[0.0, 1.0)` from a SplitMix64 state.
#[inline(always)]
pub(super) fn splitmix64_f64(state: &mut u64) -> f64 {
    const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
    ((splitmix64(state) >> 11) as f64) * INV_2_53
}

/// Compute a deterministic 64-bit hash key from point coordinates and seed.
#[inline(always)]
pub(super) fn hash_point_seed(px: f64, py: f64, seed: u64) -> u64 {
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

#[inline]
pub(crate) fn clamp_f64_to_i64(value: f64) -> i64 {
    const MIN_VAL: f64 = -9223372036854774784.0;
    const MAX_VAL: f64 = 9223372036854774784.0;
    if !value.is_finite() {
        0
    } else if value < MIN_VAL {
        i64::MIN + 2
    } else if value > MAX_VAL {
        i64::MAX - 2
    } else {
        value as i64
    }
}

#[inline]
pub(super) fn hash_bucket_coords(bx: i64, by: i64) -> usize {
    let mut h = (bx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (by as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h as usize
}

#[derive(Clone, Copy)]
struct OverflowSlot {
    bx: i64,
    by: i64,
    head: u32,
}

/// Online open-addressing hash map storing only accepted bucket heads for
/// coordinates outside the flat grid (or when `cell_size_frac` is very small).
pub(crate) struct OverflowBuckets {
    slots: Vec<OverflowSlot>,
    mask: usize,
    len: usize,
}

impl OverflowBuckets {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            slots: Vec::new(),
            mask: 0,
            len: 0,
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(super) fn get(&self, bx: i64, by: i64) -> u32 {
        if self.len == 0 {
            return EMPTY;
        }
        let mut slot = hash_bucket_coords(bx, by) & self.mask;
        loop {
            let entry = &self.slots[slot];
            if entry.head == EMPTY {
                return EMPTY;
            }
            if entry.bx == bx && entry.by == by {
                return entry.head;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn grow(&mut self, new_cap: usize) {
        let mut new_slots = vec![
            OverflowSlot {
                bx: 0,
                by: 0,
                head: EMPTY,
            };
            new_cap
        ];
        let new_mask = new_cap - 1;
        for entry in &self.slots {
            if entry.head != EMPTY {
                let mut slot = hash_bucket_coords(entry.bx, entry.by) & new_mask;
                while new_slots[slot].head != EMPTY {
                    slot = (slot + 1) & new_mask;
                }
                new_slots[slot] = *entry;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    pub(super) fn push(&mut self, bx: i64, by: i64, new_head: u32) -> u32 {
        if self.slots.is_empty() {
            self.grow(64);
        } else if (self.len + 1) * 2 > self.slots.len() {
            self.grow(self.slots.len() * 2);
        }
        let mut slot = hash_bucket_coords(bx, by) & self.mask;
        loop {
            let entry = &mut self.slots[slot];
            if entry.head == EMPTY {
                entry.bx = bx;
                entry.by = by;
                entry.head = new_head;
                self.len += 1;
                return EMPTY;
            }
            if entry.bx == bx && entry.by == by {
                let prev = entry.head;
                entry.head = new_head;
                return prev;
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

/// Cache-resident flat 2D bucket grid covering `[-1..=dim]` with seamless overflow hash map.
///
/// Out-of-range coordinates (or tiny bucket sizes where `grid_side == 0`) fall back to
/// [`OverflowBuckets`] with no branching burden in the caller.
pub(crate) struct SpatialBuckets {
    pub(crate) grid_side: usize,
    pub(crate) grid_side_u64: u64,
    pub(crate) flat_grid: Vec<u32>,
    pub(crate) overflow: OverflowBuckets,
}

impl SpatialBuckets {
    pub(crate) fn new(bucket_scale: f64) -> Self {
        let raw_cells = bucket_scale.ceil();
        let grid_side: usize =
            if raw_cells.is_finite() && raw_cells <= (MAX_FLAT_GRID_SIDE - 3) as f64 {
                (raw_cells as usize).max(1) + 2
            } else {
                0
            };
        let flat_grid = if grid_side > 0 {
            vec![EMPTY; grid_side * grid_side]
        } else {
            Vec::new()
        };
        Self {
            grid_side,
            grid_side_u64: grid_side as u64,
            flat_grid,
            overflow: OverflowBuckets::new(),
        }
    }

    #[inline(always)]
    pub(crate) fn get(&self, bx: i64, by: i64) -> u32 {
        let ux = bx.wrapping_add(1) as u64;
        let uy = by.wrapping_add(1) as u64;
        if ux < self.grid_side_u64 && uy < self.grid_side_u64 {
            self.flat_grid[(uy as usize) * self.grid_side + (ux as usize)]
        } else if !self.overflow.is_empty() {
            self.overflow.get(bx, by)
        } else {
            EMPTY
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, bx: i64, by: i64, new_head: u32) -> u32 {
        let ux = bx.wrapping_add(1) as u64;
        let uy = by.wrapping_add(1) as u64;
        if ux < self.grid_side_u64 && uy < self.grid_side_u64 {
            let cell = (uy as usize) * self.grid_side + (ux as usize);
            let prev = self.flat_grid[cell];
            self.flat_grid[cell] = new_head;
            prev
        } else {
            self.overflow.push(bx, by, new_head)
        }
    }
}
