//! Spatial-hash candidate thinning in scan order.

use super::NclCurlyError;

const EMPTY: u32 = u32::MAX;
const MAX_FLAT_GRID_SIDE: usize = 256;

#[derive(Clone, Copy)]
struct AcceptedPoint {
    x: f64,
    y: f64,
    next: u32,
}

#[derive(Clone, Copy)]
struct OverflowSlot {
    bx: i64,
    by: i64,
    head: u32,
}

#[inline]
fn clamp_f64_to_i64(value: f64) -> i64 {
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

/// Online open-addressing hash map storing only accepted bucket heads for
/// coordinates outside the flat grid (or when `spacing_frac` is very small).
struct OverflowBuckets {
    slots: Vec<OverflowSlot>,
    mask: usize,
    len: usize,
}

impl OverflowBuckets {
    #[inline]
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            mask: 0,
            len: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn get(&self, bx: i64, by: i64) -> u32 {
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
    fn push(&mut self, bx: i64, by: i64, new_head: u32) -> u32 {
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

#[inline(always)]
fn bucket_rejects(
    mut cur: u32,
    accepted: &[AcceptedPoint],
    px: f64,
    py: f64,
    inv_width: f64,
    inv_height: f64,
    spacing_sq: f64,
) -> bool {
    while cur != EMPTY {
        let acc = &accepted[cur as usize];
        let dx_value = (acc.x - px) * inv_width;
        let dy_value = (acc.y - py) * inv_height;
        if dx_value * dx_value + dy_value * dy_value < spacing_sq {
            return true;
        }
        cur = acc.next;
    }
    false
}

/// Single-pass O(N) online accepted-point spatial hash thinning.
///
/// Produces 100% bit-for-bit identical output to scan-order forward culling because:
/// 1. Euclidean distance is symmetric and IEEE-754 `(acc - p)` matches the exact
///    operand order of forward culling `(base - other)`.
/// 2. The 3x3 bucket neighborhood relation `|bx_i - bx_j| <= 1 && |by_i - by_j| <= 1`
///    is symmetric, so querying already-accepted points in a candidate's 3x3 neighborhood
///    tests the exact same pairs as culling future points from accepted points.
fn thin_scaled_points(
    points: &[f64],
    origin_x: f64,
    origin_y: f64,
    inv_width: f64,
    inv_height: f64,
    spacing_frac: f64,
) -> Vec<usize> {
    let point_count = points.len() / 2;
    if point_count == 0 {
        return Vec::new();
    }

    let spacing_frac = spacing_frac.max(1e-6);
    let spacing_sq = spacing_frac * spacing_frac;
    let bucket_scale = 1.0 / spacing_frac;
    let bucket_scale_x = inv_width * bucket_scale;
    let bucket_scale_y = inv_height * bucket_scale;

    let origin_scales_finite = origin_x.is_finite()
        && origin_y.is_finite()
        && bucket_scale_x.is_finite()
        && bucket_scale_y.is_finite();
    if !origin_scales_finite {
        return Vec::new();
    }

    // Use a cache-resident flat 2D grid covering [-1..=dim] when grid_side <= 256
    // (<= 65,536 cells = <= 256 KiB; typically ~10 KiB for spacing_frac ~ 0.02..0.05).
    // Out-of-range points (or tiny spacing_frac) seamlessly spill to `overflow`.
    let raw_cells = bucket_scale.ceil();
    let grid_side: usize = if raw_cells.is_finite() && raw_cells <= (MAX_FLAT_GRID_SIDE - 3) as f64
    {
        (raw_cells as usize).max(1) + 2
    } else {
        0
    };
    let grid_side_u64 = grid_side as u64;
    let mut flat_grid: Vec<u32> = if grid_side > 0 {
        vec![EMPTY; grid_side * grid_side]
    } else {
        Vec::new()
    };
    let mut overflow = OverflowBuckets::new();

    let est_kept = if grid_side > 0 {
        (grid_side * grid_side).min(point_count)
    } else {
        point_count.min(4096)
    };
    let mut accepted: Vec<AcceptedPoint> = Vec::with_capacity(est_kept);
    let mut selected_indices: Vec<usize> = Vec::with_capacity(est_kept);

    // Probe own bucket first (eliminates >80% of dense candidates on first check),
    // then 4 cardinal neighbors, then 4 diagonal neighbors.
    const OFFSETS: [(i64, i64); 9] = [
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

    for idx in 0..point_count {
        let px = points[idx * 2];
        let py = points[idx * 2 + 1];
        if !px.is_finite() || !py.is_finite() {
            continue;
        }

        let bx = clamp_f64_to_i64(((px - origin_x) * bucket_scale_x).floor());
        let by = clamp_f64_to_i64(((py - origin_y) * bucket_scale_y).floor());

        let mut rejected = false;
        let has_overflow = !overflow.is_empty();

        // Fast path: interior of flat_grid (all 3x3 neighbors guaranteed inside flat_grid).
        let gx = bx.wrapping_add(1) as u64;
        let gy = by.wrapping_add(1) as u64;
        if grid_side_u64 >= 3
            && gx >= 1
            && gx < grid_side_u64 - 1
            && gy >= 1
            && gy < grid_side_u64 - 1
        {
            let center_cell = (gy as usize) * grid_side + (gx as usize);
            let gs = grid_side;
            let neighbor_cells = [
                center_cell,
                center_cell - 1,
                center_cell + 1,
                center_cell - gs,
                center_cell + gs,
                center_cell - gs - 1,
                center_cell - gs + 1,
                center_cell + gs - 1,
                center_cell + gs + 1,
            ];
            for cell in neighbor_cells {
                let head = flat_grid[cell];
                if head != EMPTY
                    && bucket_rejects(head, &accepted, px, py, inv_width, inv_height, spacing_sq)
                {
                    rejected = true;
                    break;
                }
            }
            if !rejected {
                let new_id = accepted.len() as u32;
                let prev_head = flat_grid[center_cell];
                flat_grid[center_cell] = new_id;
                accepted.push(AcceptedPoint {
                    x: px,
                    y: py,
                    next: prev_head,
                });
                selected_indices.push(idx);
            }
            continue;
        }

        // General path: border of flat_grid, outside flat_grid, or grid_side == 0.
        for &(ox, oy) in &OFFSETS {
            let sx = bx + ox;
            let sy = by + oy;
            let ux = sx.wrapping_add(1) as u64;
            let uy = sy.wrapping_add(1) as u64;
            let head = if ux < grid_side_u64 && uy < grid_side_u64 {
                flat_grid[(uy as usize) * grid_side + (ux as usize)]
            } else if has_overflow {
                overflow.get(sx, sy)
            } else {
                EMPTY
            };
            if head != EMPTY
                && bucket_rejects(head, &accepted, px, py, inv_width, inv_height, spacing_sq)
            {
                rejected = true;
                break;
            }
        }

        if !rejected {
            let new_id = accepted.len() as u32;
            let prev_head = if gx < grid_side_u64 && gy < grid_side_u64 {
                let cell = (gy as usize) * grid_side + (gx as usize);
                let prev = flat_grid[cell];
                flat_grid[cell] = new_id;
                prev
            } else {
                overflow.push(bx, by, new_id)
            };
            accepted.push(AcceptedPoint {
                x: px,
                y: py,
                next: prev_head,
            });
            selected_indices.push(idx);
        }
    }

    selected_indices
}

/// Thin already-normalized `(N, 2)` viewport candidates in scan order using a spacing lattice.
pub fn thin_mapped_candidates(
    mapped_points: &[f64],
    spacing_frac: f64,
) -> Result<Vec<usize>, NclCurlyError> {
    if mapped_points.len() % 2 != 0 {
        return Err(NclCurlyError::new("mapped_points must have shape (N, 2)"));
    }
    Ok(thin_scaled_points(
        mapped_points,
        0.0,
        0.0,
        1.0,
        1.0,
        spacing_frac,
    ))
}

/// Thin display/pixel `(N, 2)` candidates in scan order after normalizing by the active viewport.
pub fn thin_display_candidates(
    display_points: &[f64],
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
    spacing_frac: f64,
) -> Result<Vec<usize>, NclCurlyError> {
    if display_points.len() % 2 != 0 {
        return Err(NclCurlyError::new("display_points must have shape (N, 2)"));
    }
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
    Ok(thin_scaled_points(
        display_points,
        viewport_x0,
        viewport_y0,
        1.0 / width,
        1.0 / height,
        spacing_frac,
    ))
}
