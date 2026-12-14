//! Shared flat-grid + open-addressing overflow spatial hash primitives.

pub(super) const EMPTY: u32 = u32::MAX;
pub(super) const MAX_FLAT_GRID_SIDE: usize = 256;

#[inline]
pub(super) fn normalize_viewport_dims(viewport_width: f64, viewport_height: f64) -> (f64, f64) {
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

#[inline]
pub(super) fn clamp_f64_to_i64(value: f64) -> i64 {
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
pub(super) struct OverflowBuckets {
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
pub(super) struct SpatialBuckets {
    pub(super) grid_side: usize,
    pub(super) grid_side_u64: u64,
    pub(super) flat_grid: Vec<u32>,
    pub(super) overflow: OverflowBuckets,
}

impl SpatialBuckets {
    pub(super) fn new(bucket_scale: f64) -> Self {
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
    pub(super) fn get(&self, bx: i64, by: i64) -> u32 {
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
    pub(super) fn push(&mut self, bx: i64, by: i64, new_head: u32) -> u32 {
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
