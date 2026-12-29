//! Shared flat-grid + open-addressing overflow spatial hash primitives.

pub(crate) const EMPTY: u32 = u32::MAX;
pub(crate) const MAX_FLAT_GRID_SIDE: usize = 256;
pub(crate) const NEIGHBOR_OFFSETS: [(i64, i64); 9] = [
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
];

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
fn hash_bucket_coords(bx: i64, by: i64) -> usize {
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
    pub(crate) fn new() -> Self {
        Self {
            slots: Vec::new(),
            mask: 0,
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if self.len > 0 {
            for slot in &mut self.slots {
                slot.head = EMPTY;
            }
            self.len = 0;
        }
    }

    #[inline]
    pub(crate) fn get(&self, bx: i64, by: i64) -> u32 {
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
    pub(crate) fn push(&mut self, bx: i64, by: i64, new_head: u32) -> u32 {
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

    #[inline]
    pub(crate) fn set_head(&mut self, bx: i64, by: i64, new_head: u32) {
        if self.len == 0 {
            if new_head != EMPTY {
                let _ = self.push(bx, by, new_head);
            }
            return;
        }
        let mut slot = hash_bucket_coords(bx, by) & self.mask;
        loop {
            let entry = &mut self.slots[slot];
            if entry.head == EMPTY {
                if new_head != EMPTY {
                    let _ = self.push(bx, by, new_head);
                }
                return;
            }
            if entry.bx == bx && entry.by == by {
                if new_head != EMPTY {
                    entry.head = new_head;
                    return;
                }
                // Backward-shift deletion preserves open-addressing probe chains.
                self.len = self.len.saturating_sub(1);
                let mut empty = slot;
                let mut cur = (empty + 1) & self.mask;
                loop {
                    let next_entry = self.slots[cur];
                    if next_entry.head == EMPTY {
                        self.slots[empty].head = EMPTY;
                        return;
                    }
                    let ideal = hash_bucket_coords(next_entry.bx, next_entry.by) & self.mask;
                    if (empty.wrapping_sub(ideal) & self.mask)
                        < (cur.wrapping_sub(ideal) & self.mask)
                    {
                        self.slots[empty] = next_entry;
                        empty = cur;
                    }
                    cur = (cur + 1) & self.mask;
                }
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

    #[inline]
    pub(crate) fn clear(&mut self) {
        if !self.flat_grid.is_empty() {
            self.flat_grid.fill(EMPTY);
        }
        self.overflow.clear();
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

    #[inline(always)]
    pub(crate) fn set_head(&mut self, bx: i64, by: i64, new_head: u32) {
        let ux = bx.wrapping_add(1) as u64;
        let uy = by.wrapping_add(1) as u64;
        if ux < self.grid_side_u64 && uy < self.grid_side_u64 {
            self.flat_grid[(uy as usize) * self.grid_side + (ux as usize)] = new_head;
        } else {
            self.overflow.set_head(bx, by, new_head);
        }
    }
}

/// Map a finite 2D point and positive `cell_size` to clamped 2D bucket
/// coordinates using [`clamp_f64_to_i64`], returning `None` for non-finite
/// inputs or invalid `cell_size`.
#[inline]
pub(crate) fn point_cell_key(x: f64, y: f64, cell_size: f64) -> Option<(i64, i64)> {
    if !x.is_finite() || !y.is_finite() || !cell_size.is_finite() || cell_size <= 0.0 {
        return None;
    }
    Some((
        clamp_f64_to_i64((x / cell_size).floor()),
        clamp_f64_to_i64((y / cell_size).floor()),
    ))
}

/// Flat-array intrusive doubly-linked spatial bucket index built on
/// [`OverflowBuckets`].
///
/// Supports O(1) insertion, O(1) arbitrary-item removal (with backward-shift
/// cleanup of empty cells), and 3x3 neighborhood traversal using
/// [`NEIGHBOR_OFFSETS`] with zero per-cell heap allocations.
pub(crate) struct DynamicOverflowBuckets {
    buckets: OverflowBuckets,
    prev: Vec<u32>,
    next: Vec<u32>,
    cell_x: Vec<i64>,
    cell_y: Vec<i64>,
    present: Vec<bool>,
}

impl DynamicOverflowBuckets {
    pub(crate) fn new(item_count: usize) -> Self {
        Self {
            buckets: OverflowBuckets::new(),
            prev: vec![EMPTY; item_count],
            next: vec![EMPTY; item_count],
            cell_x: vec![0; item_count],
            cell_y: vec![0; item_count],
            present: vec![false; item_count],
        }
    }

    #[inline]
    pub(crate) fn cell_of(&self, idx: usize) -> Option<(i64, i64)> {
        if idx < self.present.len() && self.present[idx] {
            Some((self.cell_x[idx], self.cell_y[idx]))
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, idx: usize, bx: i64, by: i64) {
        if idx >= self.present.len() || idx >= EMPTY as usize {
            return;
        }
        if self.present[idx] {
            if self.cell_x[idx] == bx && self.cell_y[idx] == by {
                return;
            }
            let _ = self.remove(idx);
        }
        let id = idx as u32;
        let old_head = self.buckets.push(bx, by, id);
        self.prev[idx] = EMPTY;
        self.next[idx] = old_head;
        if old_head != EMPTY {
            self.prev[old_head as usize] = id;
        }
        self.cell_x[idx] = bx;
        self.cell_y[idx] = by;
        self.present[idx] = true;
    }

    #[inline]
    pub(crate) fn remove(&mut self, idx: usize) -> Option<(i64, i64)> {
        if idx >= self.present.len() || !self.present[idx] {
            return None;
        }
        let bx = self.cell_x[idx];
        let by = self.cell_y[idx];
        let prev = self.prev[idx];
        let next = self.next[idx];
        if prev != EMPTY {
            self.next[prev as usize] = next;
        } else {
            self.buckets.set_head(bx, by, next);
        }
        if next != EMPTY {
            self.prev[next as usize] = prev;
        }
        self.prev[idx] = EMPTY;
        self.next[idx] = EMPTY;
        self.present[idx] = false;
        Some((bx, by))
    }

    #[inline]
    pub(crate) fn visit_neighbors(
        &self,
        cx: i64,
        cy: i64,
        mut visitor: impl FnMut(usize) -> bool,
    ) -> bool {
        if self.buckets.is_empty() {
            return true;
        }
        for &(dx, dy) in &NEIGHBOR_OFFSETS {
            let Some(nx) = cx.checked_add(dx) else {
                continue;
            };
            let Some(ny) = cy.checked_add(dy) else {
                continue;
            };
            let mut cur = self.buckets.get(nx, ny);
            while cur != EMPTY {
                let idx = cur as usize;
                cur = self.next[idx];
                if !visitor(idx) {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::{clamp_f64_to_i64, point_cell_key, DynamicOverflowBuckets};

    #[test]
    fn dynamic_overflow_buckets_insert_remove_relocate_and_neighbors() {
        let mut grid = DynamicOverflowBuckets::new(6);
        grid.insert(0, 10, 20);
        grid.insert(1, 10, 20);
        grid.insert(2, 10, 20);
        grid.insert(3, 11, 21);
        grid.insert(4, 13, 20);

        assert_eq!(grid.cell_of(1), Some((10, 20)));
        assert_eq!(grid.cell_of(5), None);

        // Remove middle (1), head (2), and tail (0) from cell (10, 20).
        assert_eq!(grid.remove(1), Some((10, 20)));
        assert_eq!(grid.remove(1), None);
        assert_eq!(grid.cell_of(1), None);

        let mut seen = Vec::new();
        assert!(grid.visit_neighbors(10, 20, |idx| {
            seen.push(idx);
            true
        }));
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 2, 3]);

        // Early-exit short-circuit stops traversal.
        let mut count = 0usize;
        assert!(!grid.visit_neighbors(10, 20, |_| {
            count += 1;
            false
        }));
        assert_eq!(count, 1);

        // Remove head (2) and sole remaining item (0).
        assert_eq!(grid.remove(2), Some((10, 20)));
        assert_eq!(grid.remove(0), Some((10, 20)));

        // Relocate item 4 into (10, 20), then verify idempotent re-insert.
        grid.insert(4, 10, 20);
        grid.insert(4, 10, 20);
        assert_eq!(grid.cell_of(4), Some((10, 20)));

        seen.clear();
        grid.visit_neighbors(10, 20, |idx| {
            seen.push(idx);
            true
        });
        seen.sort_unstable();
        assert_eq!(seen, vec![3, 4]);

        assert_eq!(grid.remove(3), Some((11, 21)));
        assert_eq!(grid.remove(4), Some((10, 20)));
        assert!(grid.buckets.is_empty());
    }

    #[test]
    fn point_cell_key_clamps_extreme_coordinates_and_rejects_invalid_inputs() {
        assert_eq!(point_cell_key(f64::NAN, 0.0, 1.0), None);
        assert_eq!(point_cell_key(0.0, f64::INFINITY, 1.0), None);
        assert_eq!(point_cell_key(0.0, 0.0, 0.0), None);
        assert_eq!(point_cell_key(0.0, 0.0, -1.0), None);

        // Large coordinates above 2^52 still map deterministically via clamp_f64_to_i64.
        assert_eq!(
            point_cell_key(1e16, -1e16, 1e-2),
            Some((
                clamp_f64_to_i64((1e16_f64 / 1e-2).floor()),
                clamp_f64_to_i64((-1e16_f64 / 1e-2).floor()),
            ))
        );
        // Overflowing beyond i64::MAX clamps safely with +-1 neighbor headroom.
        assert_eq!(
            point_cell_key(1e25, -1e25, 1e-2),
            Some((i64::MAX - 2, i64::MIN + 2))
        );
        // Division overflow to +-inf maps deterministically to 0 without panic.
        assert_eq!(point_cell_key(1e308, -1e308, 1e-2), Some((0, 0)));
    }
}
