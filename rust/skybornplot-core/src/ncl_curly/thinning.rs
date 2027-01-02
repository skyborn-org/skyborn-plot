//! Spatial-hash candidate thinning in scan, priority, hex-bin, and Poisson order.

use std::cmp::Ordering;
use std::collections::HashMap;

use rayon::prelude::*;

use super::spatial_hash::{
    clamp_f64_to_i64, hash_point_seed, validate_viewport_bounds, viewport_inv_scales,
    SpatialBuckets, EMPTY, SQRT_3_OVER_2,
};
use super::NclCurlyError;

/// Default deterministic seed for hash-shuffled thinning and Poisson-disk patterns.
pub const DEFAULT_THIN_SEED: u64 = 0x534B_5942_4F52_4E30;

const PARALLEL_HEXBIN_THRESHOLD: usize = 16_384;
const INV_SQRT_3: f64 = 0.577_350_269_189_625_8;

/// Thinning strategy used for discrete point/station placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinMethod {
    /// Scan-order (or priority-order) minimum-distance culling.
    Greedy,
    /// Order-invariant isotropic hexagonal-bin center selection.
    Hexbin,
    /// Deterministic hash-shuffled maximal Poisson-disk thinning.
    Poisson,
}

impl ThinMethod {
    /// Parse a thinning method string (`"greedy"`, `"hexbin"`, or `"poisson"`).
    pub fn parse(value: &str) -> Result<Self, NclCurlyError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "greedy" => Ok(Self::Greedy),
            "hexbin" | "hex_bin" | "hex-bin" => Ok(Self::Hexbin),
            "poisson" | "blue_noise" | "blue-noise" => Ok(Self::Poisson),
            _ => Err(NclCurlyError::new(format!(
                "{value:?} is not a valid thin_method; supported values are 'greedy', 'hexbin', 'poisson'"
            ))),
        }
    }
}

/// Configuration for hexagonal-bin center selection thinning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HexBinConfig {
    /// Minimum-distance cleanup fraction relative to hex center spacing (`0.0` disables cleanup).
    pub cleanup_min_frac: f64,
}

impl Default for HexBinConfig {
    fn default() -> Self {
        Self {
            cleanup_min_frac: 0.5,
        }
    }
}

impl HexBinConfig {
    /// Validate hexagonal-bin configuration parameters.
    pub fn validate(self) -> Result<(), NclCurlyError> {
        if !self.cleanup_min_frac.is_finite() || !(0.0..=1.0).contains(&self.cleanup_min_frac) {
            return Err(NclCurlyError::new(
                "hexbin cleanup_min_frac must be finite and within [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct AcceptedPoint {
    x: f64,
    y: f64,
    next: u32,
}

#[inline(always)]
fn norm_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline(always)]
fn compare_priority_desc(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => norm_zero(b).total_cmp(&norm_zero(a)),
    }
}

#[inline(always)]
fn compare_point_coords(ax: f64, ay: f64, bx: f64, by: f64) -> Ordering {
    norm_zero(ax)
        .total_cmp(&norm_zero(bx))
        .then_with(|| norm_zero(ay).total_cmp(&norm_zero(by)))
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

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "candidate acceptance helper takes unpacked coordinates, spatial grid state, and clearance parameters"
)]
fn try_accept_point(
    idx: usize,
    px: f64,
    py: f64,
    origin_x: f64,
    origin_y: f64,
    inv_width: f64,
    inv_height: f64,
    bucket_scale_x: f64,
    bucket_scale_y: f64,
    spacing_sq: f64,
    buckets: &mut SpatialBuckets,
    accepted: &mut Vec<AcceptedPoint>,
    selected_indices: &mut Vec<usize>,
) {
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

    if !px.is_finite() || !py.is_finite() {
        return;
    }

    let bx = clamp_f64_to_i64(((px - origin_x) * bucket_scale_x).floor());
    let by = clamp_f64_to_i64(((py - origin_y) * bucket_scale_y).floor());

    let mut rejected = false;

    // Fast path: interior of flat_grid (all 3x3 neighbors guaranteed inside flat_grid).
    let grid_side = buckets.grid_side;
    let grid_side_u64 = buckets.grid_side_u64;
    let gx = bx.wrapping_add(1) as u64;
    let gy = by.wrapping_add(1) as u64;
    if grid_side_u64 >= 3 && gx >= 1 && gx < grid_side_u64 - 1 && gy >= 1 && gy < grid_side_u64 - 1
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
            let head = buckets.flat_grid[cell];
            if head != EMPTY
                && bucket_rejects(head, accepted, px, py, inv_width, inv_height, spacing_sq)
            {
                rejected = true;
                break;
            }
        }
        if !rejected {
            let new_id = accepted.len() as u32;
            let prev_head = buckets.flat_grid[center_cell];
            buckets.flat_grid[center_cell] = new_id;
            accepted.push(AcceptedPoint {
                x: px,
                y: py,
                next: prev_head,
            });
            selected_indices.push(idx);
        }
        return;
    }

    // General path: border of flat_grid, outside flat_grid, or grid_side == 0.
    for &(ox, oy) in &OFFSETS {
        let head = buckets.get(bx + ox, by + oy);
        if head != EMPTY
            && bucket_rejects(head, accepted, px, py, inv_width, inv_height, spacing_sq)
        {
            rejected = true;
            break;
        }
    }

    if !rejected {
        let new_id = accepted.len() as u32;
        let prev_head = buckets.push(bx, by, new_id);
        accepted.push(AcceptedPoint {
            x: px,
            y: py,
            next: prev_head,
        });
        selected_indices.push(idx);
    }
}

/// Single-pass O(N) online accepted-point spatial hash thinning.
///
/// Produces 100% bit-for-bit identical output to scan-order forward culling because:
/// 1. Euclidean distance is symmetric and IEEE-754 `(acc - p)` matches the exact
///    operand order of forward culling `(base - other)`.
/// 2. The 3x3 bucket neighborhood relation `|bx_i - bx_j| <= 1 && |by_i - by_j| <= 1`
///    is symmetric, so querying already-accepted points in a candidate's 3x3 neighborhood
///    tests the exact same pairs as culling future points from accepted points.
fn thin_scaled_points_with_order(
    points: &[f64],
    order: Option<&[usize]>,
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
    let mut buckets = SpatialBuckets::new(bucket_scale);
    let grid_side = buckets.grid_side;
    let iter_count = order.map_or(point_count, <[usize]>::len);

    let est_kept = if grid_side > 0 {
        (grid_side * grid_side).min(iter_count)
    } else {
        iter_count.min(4096)
    };
    let mut accepted: Vec<AcceptedPoint> = Vec::with_capacity(est_kept);
    let mut selected_indices: Vec<usize> = Vec::with_capacity(est_kept);

    match order {
        None => {
            for idx in 0..point_count {
                try_accept_point(
                    idx,
                    points[idx * 2],
                    points[idx * 2 + 1],
                    origin_x,
                    origin_y,
                    inv_width,
                    inv_height,
                    bucket_scale_x,
                    bucket_scale_y,
                    spacing_sq,
                    &mut buckets,
                    &mut accepted,
                    &mut selected_indices,
                );
            }
        }
        Some(ord) => {
            for &idx in ord {
                try_accept_point(
                    idx,
                    points[idx * 2],
                    points[idx * 2 + 1],
                    origin_x,
                    origin_y,
                    inv_width,
                    inv_height,
                    bucket_scale_x,
                    bucket_scale_y,
                    spacing_sq,
                    &mut buckets,
                    &mut accepted,
                    &mut selected_indices,
                );
            }
        }
    }

    selected_indices
}

#[derive(Clone, Copy)]
struct HexWinner {
    idx: usize,
    q: i64,
    r: i64,
    dist_sq: f64,
    px: f64,
    py: f64,
    priority: f64,
    has_priority: bool,
}

#[inline(always)]
fn compare_hex_winners(a: &HexWinner, b: &HexWinner) -> Ordering {
    if a.has_priority || b.has_priority {
        match compare_priority_desc(a.priority, b.priority) {
            Ordering::Equal => {}
            ord => return ord,
        }
    }
    norm_zero(a.dist_sq)
        .total_cmp(&norm_zero(b.dist_sq))
        .then_with(|| compare_point_coords(a.px, a.py, b.px, b.py))
        .then_with(|| a.idx.cmp(&b.idx))
}

#[inline(always)]
fn hex_winner_beats(a: &HexWinner, b: &HexWinner) -> bool {
    compare_hex_winners(a, b).is_lt()
}

#[inline(always)]
fn cube_round_hex(u: f64, v: f64, spacing: f64, inv_spacing: f64) -> (i64, i64, f64) {
    let rf = v * (2.0 * INV_SQRT_3 * inv_spacing);
    let qf = u * inv_spacing - 0.5 * rf;
    let sf = -qf - rf;

    let mut rq = qf.round();
    let mut rr = rf.round();
    let rs = sf.round();

    let dq = (rq - qf).abs();
    let dr = (rr - rf).abs();
    let ds = (rs - sf).abs();
    if dq > dr && dq > ds {
        rq = -rr - rs;
    } else if dr > ds {
        rr = -rq - rs;
    }

    let q = clamp_f64_to_i64(rq);
    let r = clamp_f64_to_i64(rr);
    let cx = spacing * (rq + 0.5 * rr);
    let cy = spacing * SQRT_3_OVER_2 * rr;
    let dx = u - cx;
    let dy = v - cy;
    (q, r, dx * dx + dy * dy)
}

#[inline]
fn insert_hex_winner(map: &mut HashMap<(i64, i64), HexWinner>, candidate: HexWinner) {
    let key = (candidate.q, candidate.r);
    match map.get_mut(&key) {
        Some(existing) => {
            if hex_winner_beats(&candidate, existing) {
                *existing = candidate;
            }
        }
        None => {
            map.insert(key, candidate);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hexbin slice builder takes unpacked point slices, viewport bounds, and binning parameters"
)]
fn build_hex_map_slice(
    points: &[f64],
    start: usize,
    end: usize,
    origin_x: f64,
    origin_y: f64,
    inv_x: f64,
    inv_y: f64,
    spacing: f64,
    inv_spacing: f64,
    priority: Option<&[f64]>,
) -> HashMap<(i64, i64), HexWinner> {
    let has_priority = priority.is_some();
    let mut map: HashMap<(i64, i64), HexWinner> = HashMap::new();
    for idx in start..end {
        let px = points[idx * 2];
        let py = points[idx * 2 + 1];
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
        let u = (px - origin_x) * inv_x;
        let v = (py - origin_y) * inv_y;
        if !u.is_finite() || !v.is_finite() {
            continue;
        }
        let (q, r, dist_sq) = cube_round_hex(u, v, spacing, inv_spacing);
        let prio = priority.map_or(0.0, |p| p[idx]);
        insert_hex_winner(
            &mut map,
            HexWinner {
                idx,
                q,
                r,
                dist_sq,
                px,
                py,
                priority: prio,
                has_priority,
            },
        );
    }
    map
}

#[expect(
    clippy::too_many_arguments,
    reason = "hexbin thinning helper takes unpacked points, viewport bounds, spacing, and cleanup parameters"
)]
fn thin_hexbin(
    display_points: &[f64],
    origin_x: f64,
    origin_y: f64,
    inv_x: f64,
    inv_y: f64,
    spacing_frac: f64,
    priority: Option<&[f64]>,
    hexbin_config: HexBinConfig,
) -> Vec<usize> {
    let point_count = display_points.len() / 2;
    if point_count == 0 {
        return Vec::new();
    }
    let spacing = spacing_frac.max(1e-6);
    let inv_spacing = 1.0 / spacing;
    if !origin_x.is_finite()
        || !origin_y.is_finite()
        || !inv_x.is_finite()
        || !inv_y.is_finite()
        || !inv_spacing.is_finite()
    {
        return Vec::new();
    }

    let winner_map = if point_count >= PARALLEL_HEXBIN_THRESHOLD {
        const CHUNK: usize = 4096;
        let n_chunks = point_count.div_ceil(CHUNK);
        (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let start = c * CHUNK;
                let end = (start + CHUNK).min(point_count);
                build_hex_map_slice(
                    display_points,
                    start,
                    end,
                    origin_x,
                    origin_y,
                    inv_x,
                    inv_y,
                    spacing,
                    inv_spacing,
                    priority,
                )
            })
            .reduce(HashMap::new, |mut acc, part| {
                if acc.len() < part.len() {
                    let mut big = part;
                    for (_k, v) in acc {
                        insert_hex_winner(&mut big, v);
                    }
                    big
                } else {
                    for (_k, v) in part {
                        insert_hex_winner(&mut acc, v);
                    }
                    acc
                }
            })
    } else {
        build_hex_map_slice(
            display_points,
            0,
            point_count,
            origin_x,
            origin_y,
            inv_x,
            inv_y,
            spacing,
            inv_spacing,
            priority,
        )
    };

    if winner_map.is_empty() {
        return Vec::new();
    }

    let mut winners: Vec<HexWinner> = winner_map.into_values().collect();
    // Sort by permutation-invariant winner precedence before optional cross-edge cleanup.
    winners.sort_unstable_by(compare_hex_winners);

    if hexbin_config.cleanup_min_frac > 0.0 {
        let ordered_idx: Vec<usize> = winners.iter().map(|w| w.idx).collect();
        let cleanup_spacing = spacing * hexbin_config.cleanup_min_frac;
        let kept = thin_scaled_points_with_order(
            display_points,
            Some(&ordered_idx),
            origin_x,
            origin_y,
            inv_x,
            inv_y,
            cleanup_spacing,
        );
        let mut kept_winners: Vec<HexWinner> = Vec::with_capacity(kept.len());
        let mut pos_map: HashMap<usize, usize> = HashMap::with_capacity(winners.len());
        for (pos, w) in winners.iter().enumerate() {
            pos_map.insert(w.idx, pos);
        }
        for idx in kept {
            kept_winners.push(winners[pos_map[&idx]]);
        }
        winners = kept_winners;
    }

    // Output indices sorted strictly by axial cell and coordinates for permutation invariance.
    winners.sort_unstable_by(|a, b| {
        a.q.cmp(&b.q)
            .then_with(|| a.r.cmp(&b.r))
            .then_with(|| compare_point_coords(a.px, a.py, b.px, b.py))
            .then_with(|| a.idx.cmp(&b.idx))
    });
    winners.into_iter().map(|w| w.idx).collect()
}

/// Thin already-normalized `(N, 2)` viewport candidates in scan order using a spacing lattice.
pub fn thin_mapped_candidates(
    mapped_points: &[f64],
    spacing_frac: f64,
) -> Result<Vec<usize>, NclCurlyError> {
    if mapped_points.len() % 2 != 0 {
        return Err(NclCurlyError::new("mapped_points must have shape (N, 2)"));
    }
    if !spacing_frac.is_finite() || spacing_frac < 0.0 {
        return Err(NclCurlyError::new(
            "spacing_frac must be a finite non-negative number",
        ));
    }
    Ok(thin_scaled_points_with_order(
        mapped_points,
        None,
        0.0,
        0.0,
        1.0,
        1.0,
        spacing_frac,
    ))
}

/// Thin display/pixel `(N, 2)` candidates in scan order with explicit isotropic control.
pub fn thin_display_candidates_with_aspect(
    display_points: &[f64],
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
    spacing_frac: f64,
    isotropic: bool,
) -> Result<Vec<usize>, NclCurlyError> {
    if display_points.len() % 2 != 0 {
        return Err(NclCurlyError::new("display_points must have shape (N, 2)"));
    }
    validate_viewport_bounds(viewport_x0, viewport_y0, viewport_width, viewport_height)?;
    if !spacing_frac.is_finite() || spacing_frac < 0.0 {
        return Err(NclCurlyError::new(
            "spacing_frac must be a finite non-negative number",
        ));
    }
    let (inv_x, inv_y) = viewport_inv_scales(viewport_width, viewport_height, isotropic);
    Ok(thin_scaled_points_with_order(
        display_points,
        None,
        viewport_x0,
        viewport_y0,
        inv_x,
        inv_y,
        spacing_frac,
    ))
}

/// Thin display/pixel `(N, 2)` candidates in scan order using isotropic physical spacing.
pub fn thin_display_candidates(
    display_points: &[f64],
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
    spacing_frac: f64,
) -> Result<Vec<usize>, NclCurlyError> {
    thin_display_candidates_with_aspect(
        display_points,
        viewport_x0,
        viewport_y0,
        viewport_width,
        viewport_height,
        spacing_frac,
        true,
    )
}

/// Thin display/pixel `(N, 2)` candidates using greedy, priority, hex-bin, or Poisson order.
#[expect(
    clippy::too_many_arguments,
    reason = "public candidate thinning API exposes flat point, viewport, and thinning parameters for FFI callers"
)]
pub fn thin_display_candidates_ordered(
    display_points: &[f64],
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
    spacing_frac: f64,
    method: ThinMethod,
    priority: Option<&[f64]>,
    seed: u64,
    isotropic: bool,
    hexbin_config: HexBinConfig,
) -> Result<Vec<usize>, NclCurlyError> {
    if display_points.len() % 2 != 0 {
        return Err(NclCurlyError::new("display_points must have shape (N, 2)"));
    }
    validate_viewport_bounds(viewport_x0, viewport_y0, viewport_width, viewport_height)?;
    if !spacing_frac.is_finite() || spacing_frac < 0.0 {
        return Err(NclCurlyError::new(
            "spacing_frac must be a finite non-negative number",
        ));
    }
    let point_count = display_points.len() / 2;
    if let Some(prio) = priority {
        if prio.len() != point_count {
            return Err(NclCurlyError::new(
                "priority length must match number of display_points",
            ));
        }
    }
    hexbin_config.validate()?;
    if point_count == 0 {
        return Ok(Vec::new());
    }

    let (inv_x, inv_y) = viewport_inv_scales(viewport_width, viewport_height, isotropic);
    match method {
        ThinMethod::Greedy => match priority {
            None => Ok(thin_scaled_points_with_order(
                display_points,
                None,
                viewport_x0,
                viewport_y0,
                inv_x,
                inv_y,
                spacing_frac,
            )),
            Some(prio) => {
                let mut order: Vec<usize> = (0..point_count)
                    .filter(|&i| {
                        display_points[i * 2].is_finite() && display_points[i * 2 + 1].is_finite()
                    })
                    .collect();
                order.sort_unstable_by(|&a, &b| {
                    compare_priority_desc(prio[a], prio[b]).then_with(|| a.cmp(&b))
                });
                Ok(thin_scaled_points_with_order(
                    display_points,
                    Some(&order),
                    viewport_x0,
                    viewport_y0,
                    inv_x,
                    inv_y,
                    spacing_frac,
                ))
            }
        },
        ThinMethod::Poisson => {
            let mut order: Vec<usize> = Vec::with_capacity(point_count);
            let mut keys: Vec<u64> = vec![0; point_count];
            for idx in 0..point_count {
                let px = display_points[idx * 2];
                let py = display_points[idx * 2 + 1];
                if px.is_finite() && py.is_finite() {
                    keys[idx] = hash_point_seed(px, py, seed);
                    order.push(idx);
                }
            }
            order.sort_unstable_by(|&a, &b| {
                if let Some(prio) = priority {
                    match compare_priority_desc(prio[a], prio[b]) {
                        Ordering::Equal => {}
                        ord => return ord,
                    }
                }
                keys[a]
                    .cmp(&keys[b])
                    .then_with(|| {
                        compare_point_coords(
                            display_points[a * 2],
                            display_points[a * 2 + 1],
                            display_points[b * 2],
                            display_points[b * 2 + 1],
                        )
                    })
                    .then_with(|| a.cmp(&b))
            });
            Ok(thin_scaled_points_with_order(
                display_points,
                Some(&order),
                viewport_x0,
                viewport_y0,
                inv_x,
                inv_y,
                spacing_frac,
            ))
        }
        ThinMethod::Hexbin => Ok(thin_hexbin(
            display_points,
            viewport_x0,
            viewport_y0,
            inv_x,
            inv_y,
            spacing_frac,
            priority,
            hexbin_config,
        )),
    }
}
