//! Damped force-directed display-space label repulsion solver with spatial-hash broadphase
//! and deterministic radial non-overlapping candidate fallback.

use std::f64::consts::TAU;

use crate::common::prng::{hash_point_seed, splitmix64_f64};
use crate::common::spatial_hash::{clamp_f64_to_i64, SpatialBuckets, EMPTY, NEIGHBOR_OFFSETS};

use super::leader::build_leader_segments;
use super::{safe_clamp, MoveMask, RepelConfig, RepelError, RepelResult};

const COINCIDENT_EPS: f64 = 1e-6;
const SEED_MIX_SALT: u64 = 0x517C_C1B7_2722_0A95;
const HALF_NEIGHBOR_OFFSETS: [(i64, i64); 4] = [(1, 0), (-1, 1), (0, 1), (1, 1)];

fn validate_inputs(
    anchors: &[f64],
    box_sizes: &[f64],
    obstacles: &[f64],
    obstacle_boxes: &[f64],
    viewport: [f64; 4],
    config: &RepelConfig,
) -> Result<(usize, usize, usize), RepelError> {
    config.validate()?;
    if anchors.len() % 2 != 0 || box_sizes.len() % 2 != 0 {
        return Err(RepelError::new(
            "anchors and box_sizes must have shape (N, 2)",
        ));
    }
    if anchors.len() != box_sizes.len() {
        return Err(RepelError::new(
            "anchors and box_sizes must have matching length",
        ));
    }
    if obstacles.len() % 2 != 0 {
        return Err(RepelError::new("obstacles must have shape (M, 2)"));
    }
    if obstacle_boxes.len() % 4 != 0 {
        return Err(RepelError::new("obstacle_boxes must have shape (K, 4)"));
    }
    let [vx0, vy0, vx1, vy1] = viewport;
    if !vx0.is_finite() || !vy0.is_finite() || !vx1.is_finite() || !vy1.is_finite() {
        return Err(RepelError::new("viewport bounds must be finite"));
    }
    if vx1 <= vx0 || vy1 <= vy0 {
        return Err(RepelError::new(
            "viewport width and height must be positive",
        ));
    }
    let n = anchors.len() / 2;
    let p_obs = obstacles.len() / 2;
    let k_box_obs = obstacle_boxes.len() / 4;
    if n >= u32::MAX as usize || p_obs.saturating_add(k_box_obs) >= u32::MAX as usize {
        return Err(RepelError::new(
            "label or obstacle count exceeds u32 capacity",
        ));
    }
    for (idx, &val) in anchors.iter().enumerate() {
        if !val.is_finite() {
            return Err(RepelError::new(format!(
                "anchors contains non-finite value at flat index {idx}"
            )));
        }
    }
    for (idx, &val) in box_sizes.iter().enumerate() {
        if !val.is_finite() || val < 0.0 {
            return Err(RepelError::new(format!(
                "box_sizes must be finite and non-negative (flat index {idx})"
            )));
        }
    }
    for (idx, &val) in obstacles.iter().enumerate() {
        if !val.is_finite() {
            return Err(RepelError::new(format!(
                "obstacles contains non-finite value at flat index {idx}"
            )));
        }
    }
    for k in 0..k_box_obs {
        let base = k * 4;
        let x0 = obstacle_boxes[base];
        let y0 = obstacle_boxes[base + 1];
        let x1 = obstacle_boxes[base + 2];
        let y1 = obstacle_boxes[base + 3];
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return Err(RepelError::new(format!(
                "obstacle_boxes contains non-finite value at box index {k}"
            )));
        }
        if x1 < x0 || y1 < y0 {
            return Err(RepelError::new(format!(
                "obstacle_boxes requires x0 <= x1 and y0 <= y1 (box index {k})"
            )));
        }
    }
    Ok((n, p_obs, k_box_obs))
}

struct SolverBuffers {
    pos_x: Vec<f64>,
    pos_y: Vec<f64>,
    anchor_x: Vec<f64>,
    anchor_y: Vec<f64>,
    half_w: Vec<f64>,
    half_h: Vec<f64>,
    x_lo: Vec<f64>,
    x_hi: Vec<f64>,
    y_lo: Vec<f64>,
    y_hi: Vec<f64>,
    obs_x: Vec<f64>,
    obs_y: Vec<f64>,
    obs_hw: Vec<f64>,
    obs_hh: Vec<f64>,
    has_box_obstacles: bool,
}

struct SpatialIndex {
    buckets: Option<SpatialBuckets>,
    next: Vec<u32>,
    item_bx: Vec<i64>,
    item_by: Vec<i64>,
    origin_x: f64,
    origin_y: f64,
    inv_cell: f64,
}

impl SpatialIndex {
    fn new(
        enabled: bool,
        origin_x: f64,
        origin_y: f64,
        inv_cell: f64,
        vp_span: f64,
        count: usize,
    ) -> Self {
        if enabled {
            Self {
                buckets: Some(SpatialBuckets::new((vp_span * inv_cell).max(1.0))),
                next: vec![EMPTY; count],
                item_bx: vec![0; count],
                item_by: vec![0; count],
                origin_x,
                origin_y,
                inv_cell,
            }
        } else {
            Self {
                buckets: None,
                next: Vec::new(),
                item_bx: Vec::new(),
                item_by: Vec::new(),
                origin_x,
                origin_y,
                inv_cell,
            }
        }
    }

    #[inline(always)]
    fn bucket_of(&self, x: f64, y: f64) -> (i64, i64) {
        (
            clamp_f64_to_i64(((x - self.origin_x) * self.inv_cell).floor()),
            clamp_f64_to_i64(((y - self.origin_y) * self.inv_cell).floor()),
        )
    }

    #[inline]
    fn rebuild(&mut self, xs: &[f64], ys: &[f64]) {
        let Some(buckets) = self.buckets.as_mut() else {
            return;
        };
        buckets.clear();
        for (i, (&px, &py)) in xs.iter().zip(ys.iter()).enumerate() {
            let bx = clamp_f64_to_i64(((px - self.origin_x) * self.inv_cell).floor());
            let by = clamp_f64_to_i64(((py - self.origin_y) * self.inv_cell).floor());
            self.item_bx[i] = bx;
            self.item_by[i] = by;
            let prev = buckets.push(bx, by, i as u32);
            self.next[i] = prev;
        }
    }

    #[inline]
    fn rebuild_subset(&mut self, indices: &[usize], xs: &[f64], ys: &[f64]) {
        let Some(buckets) = self.buckets.as_mut() else {
            return;
        };
        buckets.clear();
        for &k in indices {
            let bx = clamp_f64_to_i64(((xs[k] - self.origin_x) * self.inv_cell).floor());
            let by = clamp_f64_to_i64(((ys[k] - self.origin_y) * self.inv_cell).floor());
            self.item_bx[k] = bx;
            self.item_by[k] = by;
            let prev = buckets.push(bx, by, k as u32);
            self.next[k] = prev;
        }
    }

    #[inline]
    fn relocate(&mut self, idx: usize, new_x: f64, new_y: f64) {
        let Some(buckets) = self.buckets.as_mut() else {
            return;
        };
        let new_bx = clamp_f64_to_i64(((new_x - self.origin_x) * self.inv_cell).floor());
        let new_by = clamp_f64_to_i64(((new_y - self.origin_y) * self.inv_cell).floor());
        let old_bx = self.item_bx[idx];
        let old_by = self.item_by[idx];
        if new_bx == old_bx && new_by == old_by {
            return;
        }
        let target = idx as u32;
        let head = buckets.get(old_bx, old_by);
        if head == target {
            buckets.set_head(old_bx, old_by, self.next[idx]);
        } else {
            let mut prev = head;
            while prev != EMPTY {
                let nxt = self.next[prev as usize];
                if nxt == target {
                    self.next[prev as usize] = self.next[idx];
                    break;
                }
                prev = nxt;
            }
        }
        self.item_bx[idx] = new_bx;
        self.item_by[idx] = new_by;
        self.next[idx] = buckets.push(new_bx, new_by, target);
    }

    #[inline(always)]
    fn visit_bucket_neighbors(
        &self,
        buckets: &SpatialBuckets,
        x: f64,
        y: f64,
        mut visitor: impl FnMut(usize) -> bool,
    ) -> bool {
        let (bx, by) = self.bucket_of(x, y);
        for &(ox_off, oy_off) in &NEIGHBOR_OFFSETS {
            let mut cur = buckets.get(bx + ox_off, by + oy_off);
            while cur != EMPTY {
                let j = cur as usize;
                cur = self.next[j];
                if !visitor(j) {
                    return false;
                }
            }
        }
        true
    }

    #[inline(always)]
    fn visit_candidates(
        &self,
        x: f64,
        y: f64,
        total_count: usize,
        mut visitor: impl FnMut(usize) -> bool,
    ) -> bool {
        if let Some(buckets) = self.buckets.as_ref() {
            self.visit_bucket_neighbors(buckets, x, y, visitor)
        } else {
            for j in 0..total_count {
                if !visitor(j) {
                    return false;
                }
            }
            true
        }
    }

    #[inline(always)]
    fn visit_subset_candidates(
        &self,
        x: f64,
        y: f64,
        indices: &[usize],
        mut visitor: impl FnMut(usize) -> bool,
    ) -> bool {
        if let Some(buckets) = self.buckets.as_ref() {
            self.visit_bucket_neighbors(buckets, x, y, visitor)
        } else {
            for &k in indices {
                if !visitor(k) {
                    return false;
                }
            }
            true
        }
    }

    #[inline]
    fn visit_unique_pairs(&self, total_count: usize, mut visitor: impl FnMut(usize, usize)) {
        if let Some(buckets) = self.buckets.as_ref() {
            for i in 0..total_count {
                let bx = self.item_bx[i];
                let by = self.item_by[i];
                let mut cur = buckets.get(bx, by);
                while cur != EMPTY {
                    let j = cur as usize;
                    cur = self.next[j];
                    if j > i {
                        visitor(i, j);
                    }
                }
                for &(ox_off, oy_off) in &HALF_NEIGHBOR_OFFSETS {
                    let mut cur_nb = buckets.get(bx + ox_off, by + oy_off);
                    while cur_nb != EMPTY {
                        let j = cur_nb as usize;
                        cur_nb = self.next[j];
                        if i < j {
                            visitor(i, j);
                        } else {
                            visitor(j, i);
                        }
                    }
                }
            }
        } else {
            for i in 0..total_count {
                for j in (i + 1)..total_count {
                    visitor(i, j);
                }
            }
        }
    }
}

struct ObstacleIndex {
    small_indices: Vec<usize>,
    large_indices: Vec<usize>,
    small_index: SpatialIndex,
    large_index: SpatialIndex,
}

impl ObstacleIndex {
    fn new(
        n: usize,
        bufs: &SolverBuffers,
        max_eff_w: f64,
        max_eff_h: f64,
        viewport: [f64; 4],
        config: &RepelConfig,
    ) -> Self {
        let total_obs = bufs.obs_x.len();
        let [vx0, vy0, vx1, vy1] = viewport;
        let vp_span = (vx1 - vx0).max(vy1 - vy0);
        let small_limit = config.point_padding_px.max(0.5 * max_eff_w.max(max_eff_h));

        let mut small_indices = Vec::new();
        let mut large_indices = Vec::new();
        let mut max_small_hw = 0.0_f64;
        let mut max_small_hh = 0.0_f64;
        let mut max_large_hw = 0.0_f64;
        let mut max_large_hh = 0.0_f64;

        for k in 0..total_obs {
            let hw = bufs.obs_hw[k];
            let hh = bufs.obs_hh[k];
            if hw <= small_limit && hh <= small_limit {
                small_indices.push(k);
                max_small_hw = max_small_hw.max(hw);
                max_small_hh = max_small_hh.max(hh);
            } else {
                large_indices.push(k);
                max_large_hw = max_large_hw.max(hw);
                max_large_hh = max_large_hh.max(hh);
            }
        }

        let small_cell = (0.5 * max_eff_w + max_small_hw + config.settle_eps_px)
            .max(0.5 * max_eff_h + max_small_hh + config.settle_eps_px)
            .max(1.0);
        let large_cell = (0.5 * max_eff_w + max_large_hw + config.settle_eps_px)
            .max(0.5 * max_eff_h + max_large_hh + config.settle_eps_px)
            .max(1.0);

        let use_small_bp = !small_indices.is_empty()
            && (n > config.broadphase_threshold
                || small_indices.len() > config.broadphase_threshold);
        let use_large_bp = large_indices.len() > config.broadphase_threshold;

        let mut small_index =
            SpatialIndex::new(use_small_bp, vx0, vy0, 1.0 / small_cell, vp_span, total_obs);
        if use_small_bp {
            small_index.rebuild_subset(&small_indices, &bufs.obs_x, &bufs.obs_y);
        }

        let mut large_index =
            SpatialIndex::new(use_large_bp, vx0, vy0, 1.0 / large_cell, vp_span, total_obs);
        if use_large_bp {
            large_index.rebuild_subset(&large_indices, &bufs.obs_x, &bufs.obs_y);
        }

        Self {
            small_indices,
            large_indices,
            small_index,
            large_index,
        }
    }

    #[inline(always)]
    fn visit_candidates(&self, x: f64, y: f64, mut visitor: impl FnMut(usize) -> bool) -> bool {
        if !self.small_indices.is_empty()
            && !self
                .small_index
                .visit_subset_candidates(x, y, &self.small_indices, &mut visitor)
        {
            return false;
        }
        if !self.large_indices.is_empty()
            && !self
                .large_index
                .visit_subset_candidates(x, y, &self.large_indices, &mut visitor)
        {
            return false;
        }
        true
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "AABB overlap kernel takes eight unpacked box bounds directly in a hot repulsion loop"
)]
#[inline(always)]
fn aabb_overlaps(
    ax: f64,
    ay: f64,
    ahw: f64,
    ahh: f64,
    bx: f64,
    by: f64,
    bhw: f64,
    bhh: f64,
) -> bool {
    (ahw + bhw) - (ax - bx).abs() > 0.0 && (ahh + bhh) - (ay - by).abs() > 0.0
}

#[expect(
    clippy::too_many_arguments,
    reason = "AABB separation kernel takes eight unpacked box bounds and force scale directly in a hot loop"
)]
#[inline(always)]
fn separation_impulse(
    dx: f64,
    dy: f64,
    sum_hw: f64,
    sum_hh: f64,
    ox: f64,
    oy: f64,
    push_bias_px: f64,
    seed_a: usize,
    seed_b: usize,
    seed: u64,
    config: &RepelConfig,
) -> (f64, f64) {
    let mut nx = if sum_hw > COINCIDENT_EPS {
        dx / sum_hw
    } else {
        0.0
    };
    let mut ny = if sum_hh > COINCIDENT_EPS {
        dy / sum_hh
    } else {
        0.0
    };
    let mut norm = nx.hypot(ny);
    if norm < COINCIDENT_EPS {
        let h = hash_point_seed(seed_a as f64, seed_b as f64, seed);
        let angle = ((h & 0xFFFF) as f64 / 65536.0) * TAU;
        nx = angle.cos();
        ny = angle.sin();
        norm = 1.0;
    }
    let inv_norm = 1.0 / norm;
    let mag = config.force_repel * (config.overlap_push_gain * ox.min(oy) + push_bias_px);
    (nx * inv_norm * mag, ny * inv_norm * mag)
}

#[inline]
fn fallback_unit_dir(mask: MoveMask, seed_a: usize, seed_b: usize, seed: u64) -> (f64, f64) {
    let mut dirs = [(0.0_f64, 0.0_f64); 4];
    let mut count = 0usize;
    if mask.allow_pos_x() {
        dirs[count] = (1.0, 0.0);
        count += 1;
    }
    if mask.allow_neg_x() {
        dirs[count] = (-1.0, 0.0);
        count += 1;
    }
    if mask.allow_pos_y() {
        dirs[count] = (0.0, 1.0);
        count += 1;
    }
    if mask.allow_neg_y() {
        dirs[count] = (0.0, -1.0);
        count += 1;
    }
    if count == 0 {
        return (0.0, 0.0);
    }
    let h = hash_point_seed(seed_a as f64, seed_b as f64, seed);
    dirs[(h as usize) % count]
}

#[expect(
    clippy::too_many_arguments,
    reason = "box-pair repulsion helper takes unpacked box geometry, force weights, and displacement accumulators"
)]
#[inline]
fn accumulate_box_pair(
    i: usize,
    j: usize,
    push_bias_px: f64,
    bufs: &SolverBuffers,
    config: &RepelConfig,
    disp_x: &mut [f64],
    disp_y: &mut [f64],
    colliding: &mut [bool],
) {
    let dx = bufs.pos_x[i] - bufs.pos_x[j];
    let dy = bufs.pos_y[i] - bufs.pos_y[j];
    let sum_hw = bufs.half_w[i] + bufs.half_w[j];
    let sum_hh = bufs.half_h[i] + bufs.half_h[j];
    let ox = sum_hw - dx.abs();
    let oy = sum_hh - dy.abs();
    if ox > 0.0 && oy > 0.0 {
        colliding[i] = true;
        colliding[j] = true;
        let mask = config.move_text;
        if mask.is_empty() {
            return;
        }
        let (px, py) = separation_impulse(
            dx,
            dy,
            sum_hw,
            sum_hh,
            ox,
            oy,
            push_bias_px,
            i,
            j,
            config.seed,
            config,
        );
        let (ix, iy) = mask.apply(0.5 * px, 0.5 * py);
        let (jx, jy) = mask.apply(-0.5 * px, -0.5 * py);
        if ix.hypot(iy) < COINCIDENT_EPS && jx.hypot(jy) < COINCIDENT_EPS {
            let mag = px.hypot(py);
            let (fx, fy) = fallback_unit_dir(mask, i, j, config.seed);
            let (fb_ix, fb_iy) = mask.apply(0.5 * fx * mag, 0.5 * fy * mag);
            let (fb_jx, fb_jy) = mask.apply(-0.5 * fx * mag, -0.5 * fy * mag);
            if fb_jx == 0.0 && fb_jy == 0.0 {
                disp_x[i] += fx * mag;
                disp_y[i] += fy * mag;
            } else {
                disp_x[i] += fb_ix;
                disp_y[i] += fb_iy;
                disp_x[j] += fb_jx;
                disp_y[j] += fb_jy;
            }
        } else {
            disp_x[i] += ix;
            disp_y[i] += iy;
            disp_x[j] += jx;
            disp_y[j] += jy;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "box-obstacle repulsion helper takes unpacked box and obstacle geometry with displacement accumulators"
)]
#[inline]
fn accumulate_box_obstacle(
    i: usize,
    k: usize,
    push_bias_px: f64,
    bufs: &SolverBuffers,
    config: &RepelConfig,
    disp_x: &mut [f64],
    disp_y: &mut [f64],
    colliding: &mut [bool],
) {
    let dx = bufs.pos_x[i] - bufs.obs_x[k];
    let dy = bufs.pos_y[i] - bufs.obs_y[k];
    let sum_hw = bufs.half_w[i] + bufs.obs_hw[k];
    let sum_hh = bufs.half_h[i] + bufs.obs_hh[k];
    let ox = sum_hw - dx.abs();
    let oy = sum_hh - dy.abs();
    if ox > 0.0 && oy > 0.0 {
        colliding[i] = true;
        let mask = config.move_static;
        if mask.is_empty() {
            return;
        }
        let (px, py) = separation_impulse(
            dx,
            dy,
            sum_hw,
            sum_hh,
            ox,
            oy,
            push_bias_px,
            i,
            k,
            config.seed ^ SEED_MIX_SALT,
            config,
        );
        let (mx, my) = mask.apply(px, py);
        if mx.hypot(my) < COINCIDENT_EPS {
            let mag = px.hypot(py);
            let (fx, fy) = fallback_unit_dir(mask, i, k, config.seed ^ SEED_MIX_SALT);
            disp_x[i] += fx * mag;
            disp_y[i] += fy * mag;
        } else {
            disp_x[i] += mx;
            disp_y[i] += my;
        }
    }
}

fn is_candidate_clear(
    idx: usize,
    cx: f64,
    cy: f64,
    bufs: &SolverBuffers,
    config: &RepelConfig,
    box_index: &SpatialIndex,
    obs_index: &ObstacleIndex,
) -> bool {
    if config.ensure_inside_axes
        && (cx < bufs.x_lo[idx]
            || cx > bufs.x_hi[idx]
            || cy < bufs.y_lo[idx]
            || cy > bufs.y_hi[idx])
    {
        return false;
    }
    let hw_i = bufs.half_w[idx];
    let hh_i = bufs.half_h[idx];

    let clear_boxes = box_index.visit_candidates(cx, cy, bufs.pos_x.len(), |j| {
        j == idx
            || !aabb_overlaps(
                cx,
                cy,
                hw_i,
                hh_i,
                bufs.pos_x[j],
                bufs.pos_y[j],
                bufs.half_w[j],
                bufs.half_h[j],
            )
    });
    if !clear_boxes {
        return false;
    }

    if bufs.obs_x.is_empty() {
        return true;
    }
    obs_index.visit_candidates(cx, cy, |k| {
        !aabb_overlaps(
            cx,
            cy,
            hw_i,
            hh_i,
            bufs.obs_x[k],
            bufs.obs_y[k],
            bufs.obs_hw[k],
            bufs.obs_hh[k],
        )
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "ring-search placement helper takes unpacked anchor, box bounds, obstacles, and viewport constraints"
)]
fn find_clear_ring_candidate(
    idx: usize,
    center_x: f64,
    center_y: f64,
    angle_shift: usize,
    unit_dirs: &[(f64, f64)],
    fallback_mask: MoveMask,
    bufs: &SolverBuffers,
    config: &RepelConfig,
    box_index: &SpatialIndex,
    obs_index: &ObstacleIndex,
) -> Option<(f64, f64)> {
    let rings = config.fallback_rings;
    let angles = unit_dirs.len();
    if rings == 0 || angles == 0 || fallback_mask.is_empty() {
        return None;
    }
    let r_span = config.fallback_max_radius_px - config.fallback_min_radius_px;
    let allows_x = fallback_mask.allows_x();
    let allows_y = fallback_mask.allows_y();
    for r_idx in 0..rings {
        let rad = if rings == 1 {
            config.fallback_min_radius_px
        } else {
            config.fallback_min_radius_px + r_span * ((r_idx as f64) / ((rings - 1) as f64))
        };
        if !allows_x {
            let signs = if angle_shift % 2 == 0 {
                [1.0_f64, -1.0_f64]
            } else {
                [-1.0_f64, 1.0_f64]
            };
            for sign in signs {
                if (sign > 0.0 && !fallback_mask.allow_pos_y())
                    || (sign < 0.0 && !fallback_mask.allow_neg_y())
                {
                    continue;
                }
                let cand_y = center_y + sign * rad;
                if is_candidate_clear(idx, center_x, cand_y, bufs, config, box_index, obs_index) {
                    return Some((center_x, cand_y));
                }
            }
            continue;
        }
        if !allows_y {
            let signs = if angle_shift % 2 == 0 {
                [1.0_f64, -1.0_f64]
            } else {
                [-1.0_f64, 1.0_f64]
            };
            for sign in signs {
                if (sign > 0.0 && !fallback_mask.allow_pos_x())
                    || (sign < 0.0 && !fallback_mask.allow_neg_x())
                {
                    continue;
                }
                let cand_x = center_x + sign * rad;
                if is_candidate_clear(idx, cand_x, center_y, bufs, config, box_index, obs_index) {
                    return Some((cand_x, center_y));
                }
            }
            continue;
        }
        for step in 0..angles {
            let (cos_a, sin_a) = unit_dirs[(step + angle_shift) % angles];
            if (cos_a > COINCIDENT_EPS && !fallback_mask.allow_pos_x())
                || (cos_a < -COINCIDENT_EPS && !fallback_mask.allow_neg_x())
                || (sin_a > COINCIDENT_EPS && !fallback_mask.allow_pos_y())
                || (sin_a < -COINCIDENT_EPS && !fallback_mask.allow_neg_y())
            {
                continue;
            }
            let (dx, dy) = fallback_mask.apply(rad * cos_a, rad * sin_a);
            let cand_x = center_x + dx;
            let cand_y = center_y + dy;
            if is_candidate_clear(idx, cand_x, cand_y, bufs, config, box_index, obs_index) {
                return Some((cand_x, cand_y));
            }
        }
    }
    None
}

#[inline]
fn position_clear_of_obstacles(
    idx: usize,
    cx: f64,
    cy: f64,
    margin: f64,
    bufs: &SolverBuffers,
    obs_index: &ObstacleIndex,
) -> bool {
    if bufs.obs_x.is_empty() {
        return true;
    }
    let hw = bufs.half_w[idx] + margin;
    let hh = bufs.half_h[idx] + margin;
    obs_index.visit_candidates(cx, cy, |k| {
        !aabb_overlaps(
            cx,
            cy,
            hw,
            hh,
            bufs.obs_x[k],
            bufs.obs_y[k],
            bufs.obs_hw[k],
            bufs.obs_hh[k],
        )
    })
}

/// Solve non-overlapping display-pixel label center positions and clipped leader-line segments.
///
/// Arguments:
/// - `anchors`: Flat `(N, 2)` slice of anchor coordinates `[ax0, ay0, ...]` in display pixels.
/// - `box_sizes`: Flat `(N, 2)` slice of rendered label dimensions `[w0, h0, ...]` in pixels.
/// - `obstacles`: Flat `(M, 2)` slice of point obstacle coordinates `[ox0, oy0, ...]` in pixels.
/// - `obstacle_boxes`: Optional flat `(K, 4)` slice of box obstacles `[x0, y0, x1, y1, ...]` in pixels.
/// - `viewport`: Axes display bounds `[vx0, vy0, vx1, vy1]` in pixels.
/// - `config`: Validated [`RepelConfig`] controlling repulsion, tether springs, and leader lines.
pub fn repel_boxes(
    anchors: &[f64],
    box_sizes: &[f64],
    obstacles: &[f64],
    obstacle_boxes: Option<&[f64]>,
    viewport: [f64; 4],
    config: &RepelConfig,
) -> Result<RepelResult, RepelError> {
    let box_obs_slice = obstacle_boxes.unwrap_or(&[]);
    let (n, p_obs, k_box_obs) = validate_inputs(
        anchors,
        box_sizes,
        obstacles,
        box_obs_slice,
        viewport,
        config,
    )?;
    if n == 0 {
        return Ok(RepelResult::default());
    }

    let total_obs = p_obs + k_box_obs;
    let [vx0, vy0, vx1, vy1] = viewport;
    let vp_w = vx1 - vx0;
    let vp_h = vy1 - vy0;

    let mut pos_x = Vec::with_capacity(n);
    let mut pos_y = Vec::with_capacity(n);
    let mut anchor_x = Vec::with_capacity(n);
    let mut anchor_y = Vec::with_capacity(n);
    let mut half_w = Vec::with_capacity(n);
    let mut half_h = Vec::with_capacity(n);
    let mut x_lo = Vec::with_capacity(n);
    let mut x_hi = Vec::with_capacity(n);
    let mut y_lo = Vec::with_capacity(n);
    let mut y_hi = Vec::with_capacity(n);

    let mut max_eff_w = 0.0_f64;
    let mut max_eff_h = 0.0_f64;

    let apply_kick = config.max_iter > 0
        && (config.init_offset_x_px > 0.0 || config.init_offset_y_px > 0.0)
        && (n > 1 || total_obs > 0)
        && !config.move_explode.is_empty();
    let mut rng = config.seed ^ SEED_MIX_SALT;

    for i in 0..n {
        let base = i * 2;
        let ax = anchors[base];
        let ay = anchors[base + 1];
        let hw = 0.5 * box_sizes[base] + config.padding_px;
        let hh = 0.5 * box_sizes[base + 1] + config.padding_px;
        max_eff_w = max_eff_w.max(2.0 * hw);
        max_eff_h = max_eff_h.max(2.0 * hh);

        let xl = vx0 + config.xlim_pad_px + hw;
        let xh = vx1 - config.xlim_pad_px - hw;
        let yl = vy0 + config.ylim_pad_px + hh;
        let yh = vy1 - config.ylim_pad_px - hh;

        let (ix, iy) = if apply_kick {
            let jitter = 0.25 * (splitmix64_f64(&mut rng) - 0.5);
            let angle = (TAU * (i as f64) / (n as f64)) + jitter * TAU;
            let (kx, ky) = config.move_explode.apply(
                angle.cos() * config.init_offset_x_px,
                angle.sin() * config.init_offset_y_px,
            );
            (ax + kx, ay + ky)
        } else {
            let _ = splitmix64_f64(&mut rng);
            (ax, ay)
        };

        anchor_x.push(ax);
        anchor_y.push(ay);
        half_w.push(hw);
        half_h.push(hh);
        x_lo.push(xl);
        x_hi.push(xh);
        y_lo.push(yl);
        y_hi.push(yh);
        if config.ensure_inside_axes {
            pos_x.push(safe_clamp(ix, xl, xh));
            pos_y.push(safe_clamp(iy, yl, yh));
        } else {
            pos_x.push(ix);
            pos_y.push(iy);
        }
    }

    let mut obs_x = Vec::with_capacity(total_obs);
    let mut obs_y = Vec::with_capacity(total_obs);
    let mut obs_hw = Vec::with_capacity(total_obs);
    let mut obs_hh = Vec::with_capacity(total_obs);
    for k in 0..p_obs {
        let base = k * 2;
        obs_x.push(obstacles[base]);
        obs_y.push(obstacles[base + 1]);
        obs_hw.push(config.point_padding_px);
        obs_hh.push(config.point_padding_px);
    }
    for k in 0..k_box_obs {
        let base = k * 4;
        let bx0 = box_obs_slice[base];
        let by0 = box_obs_slice[base + 1];
        let bx1 = box_obs_slice[base + 2];
        let by1 = box_obs_slice[base + 3];
        let bhw = 0.5 * (bx1 - bx0);
        let bhh = 0.5 * (by1 - by0);
        obs_x.push(0.5 * (bx0 + bx1));
        obs_y.push(0.5 * (by0 + by1));
        obs_hw.push(bhw);
        obs_hh.push(bhh);
    }

    let mut bufs = SolverBuffers {
        pos_x,
        pos_y,
        anchor_x,
        anchor_y,
        half_w,
        half_h,
        x_lo,
        x_hi,
        y_lo,
        y_hi,
        obs_x,
        obs_y,
        obs_hw,
        obs_hh,
        has_box_obstacles: k_box_obs > 0,
    };

    let box_cell = max_eff_w.max(max_eff_h).max(1.0);
    let use_box_bp = n > config.broadphase_threshold;
    let vp_span = vp_w.max(vp_h);

    let mut box_index = SpatialIndex::new(use_box_bp, vx0, vy0, 1.0 / box_cell, vp_span, n);
    let obs_index = ObstacleIndex::new(n, &bufs, max_eff_w, max_eff_h, viewport, config);

    let anchor_blocked: Vec<bool> = if total_obs > 0 {
        (0..n)
            .map(|i| {
                !position_clear_of_obstacles(
                    i,
                    bufs.anchor_x[i],
                    bufs.anchor_y[i],
                    config.settle_eps_px,
                    &bufs,
                    &obs_index,
                )
            })
            .collect()
    } else {
        vec![false; n]
    };

    let mut disp_x = vec![0.0_f64; n];
    let mut disp_y = vec![0.0_f64; n];
    let mut vel_x = vec![0.0_f64; n];
    let mut vel_y = vec![0.0_f64; n];
    let mut colliding = vec![false; n];

    let spring_end = ((config.max_iter as f64) * config.spring_decay_frac)
        .round()
        .max(1.0) as usize;
    let cool_horizon = spring_end.saturating_mul(2).min(config.max_iter).max(1) as f64;
    let mut iterations_done = 0usize;
    let mut best_colliding = n + 1;
    let mut stalled_iters = 0usize;
    let mut had_collision = false;
    let mut last_any_colliding = config.max_iter > 0;

    for it in 0..config.max_iter {
        iterations_done = it + 1;
        disp_x.fill(0.0);
        disp_y.fill(0.0);
        colliding.fill(false);

        let cool = 1.0 - (1.0 - config.bias_min_frac) * ((it as f64) / cool_horizon).min(1.0);
        let push_bias_px = config.overlap_push_bias_px * cool;

        box_index.rebuild(&bufs.pos_x, &bufs.pos_y);
        box_index.visit_unique_pairs(n, |i, j| {
            accumulate_box_pair(
                i,
                j,
                push_bias_px,
                &bufs,
                config,
                &mut disp_x,
                &mut disp_y,
                &mut colliding,
            );
        });

        if total_obs > 0 {
            for i in 0..n {
                obs_index.visit_candidates(bufs.pos_x[i], bufs.pos_y[i], |k| {
                    accumulate_box_obstacle(
                        i,
                        k,
                        push_bias_px,
                        &bufs,
                        config,
                        &mut disp_x,
                        &mut disp_y,
                        &mut colliding,
                    );
                    true
                });
            }
        }

        let colliding_count = colliding.iter().filter(|&&c| c).count();
        let any_colliding = colliding_count > 0;
        if any_colliding {
            had_collision = true;
        } else if iterations_done >= config.early_stop_min_iter
            && (had_collision || it + 1 >= spring_end)
        {
            last_any_colliding = false;
            break;
        }

        if it < spring_end && config.force_pull > 0.0 && !config.move_pull.is_empty() {
            let k_spring = config.force_pull * (1.0 - (it as f64) / (spring_end as f64));
            let guard = config.point_padding_px + config.settle_eps_px;
            for i in 0..n {
                if !colliding[i] {
                    let (pull_x, pull_y) = config.move_pull.apply(
                        k_spring * (bufs.anchor_x[i] - bufs.pos_x[i]),
                        k_spring * (bufs.anchor_y[i] - bufs.pos_y[i]),
                    );
                    if pull_x == 0.0 && pull_y == 0.0 {
                        continue;
                    }
                    if anchor_blocked[i] {
                        let cx = bufs.pos_x[i] + pull_x;
                        let cy = bufs.pos_y[i] + pull_y;
                        if bufs.has_box_obstacles {
                            if position_clear_of_obstacles(
                                i,
                                cx,
                                cy,
                                config.settle_eps_px,
                                &bufs,
                                &obs_index,
                            ) {
                                disp_x[i] += pull_x;
                                disp_y[i] += pull_y;
                            }
                        } else {
                            let req_x = bufs.half_w[i] + guard;
                            let req_y = bufs.half_h[i] + guard;
                            let clear_both = (cx - bufs.anchor_x[i]).abs() >= req_x
                                || (cy - bufs.anchor_y[i]).abs() >= req_y;
                            if clear_both {
                                disp_x[i] += pull_x;
                                disp_y[i] += pull_y;
                            } else if (cx - bufs.anchor_x[i]).abs() >= req_x {
                                disp_x[i] += pull_x;
                            } else if (cy - bufs.anchor_y[i]).abs() >= req_y {
                                disp_y[i] += pull_y;
                            }
                        }
                    } else {
                        disp_x[i] += pull_x;
                        disp_y[i] += pull_y;
                    }
                }
            }
        }

        let saddle_mask = config.move_text.union(config.move_static);
        let saddle_eps = 0.5 * config.force_repel * push_bias_px;
        if saddle_eps > 0.0 && !saddle_mask.is_empty() {
            for i in 0..n {
                if colliding[i] && disp_x[i].hypot(disp_y[i]) < saddle_eps {
                    let h = hash_point_seed(i as f64, it as f64, config.seed ^ SEED_MIX_SALT);
                    let angle = ((h & 0xFFFF) as f64 / 65536.0) * TAU;
                    let nudge = config.force_repel * config.overlap_push_bias_px;
                    let (nx, ny) = saddle_mask.apply(angle.cos() * nudge, angle.sin() * nudge);
                    if nx.hypot(ny) < COINCIDENT_EPS {
                        let (fx, fy) =
                            fallback_unit_dir(saddle_mask, i, it, config.seed ^ SEED_MIX_SALT);
                        disp_x[i] += fx * nudge;
                        disp_y[i] += fy * nudge;
                    } else {
                        disp_x[i] += nx;
                        disp_y[i] += ny;
                    }
                }
            }
        }

        let mut max_step_sq = 0.0_f64;
        for i in 0..n {
            let next_vx = if vel_x[i] * disp_x[i] > 0.0 {
                config.momentum * vel_x[i] + disp_x[i]
            } else {
                disp_x[i]
            };
            let next_vy = if vel_y[i] * disp_y[i] > 0.0 {
                config.momentum * vel_y[i] + disp_y[i]
            } else {
                disp_y[i]
            };
            vel_x[i] = next_vx.clamp(-config.max_step_px, config.max_step_px);
            vel_y[i] = next_vy.clamp(-config.max_step_px, config.max_step_px);
            let (new_x, new_y) = if config.ensure_inside_axes {
                (
                    safe_clamp(bufs.pos_x[i] + vel_x[i], bufs.x_lo[i], bufs.x_hi[i]),
                    safe_clamp(bufs.pos_y[i] + vel_y[i], bufs.y_lo[i], bufs.y_hi[i]),
                )
            } else {
                (bufs.pos_x[i] + vel_x[i], bufs.pos_y[i] + vel_y[i])
            };
            let moved_x = new_x - bufs.pos_x[i];
            let moved_y = new_y - bufs.pos_y[i];
            max_step_sq = max_step_sq.max(moved_x * moved_x + moved_y * moved_y);
            bufs.pos_x[i] = new_x;
            bufs.pos_y[i] = new_y;
        }

        if !any_colliding
            && iterations_done >= config.early_stop_min_iter
            && max_step_sq <= config.settle_eps_px * config.settle_eps_px
        {
            last_any_colliding = max_step_sq > 0.0;
            break;
        }

        if colliding_count < best_colliding {
            best_colliding = colliding_count;
            stalled_iters = 0;
        } else if iterations_done >= config.early_stop_min_iter && it >= spring_end / 2 {
            stalled_iters += 1;
            if config.stall_patience > 0
                && stalled_iters >= config.stall_patience
                && colliding_count <= (n / 4).max(8)
            {
                break;
            }
        }
    }

    let fallback_mask = config
        .move_text
        .union(config.move_static)
        .union(config.move_explode);
    if last_any_colliding
        && config.max_iter > 0
        && config.fallback_rings > 0
        && !fallback_mask.is_empty()
    {
        box_index.rebuild(&bufs.pos_x, &bufs.pos_y);
        let angles = config.fallback_angles;
        let unit_dirs: Vec<(f64, f64)> = (0..angles)
            .map(|a_idx| {
                let ang = TAU * ((a_idx as f64) / (angles as f64));
                (ang.cos(), ang.sin())
            })
            .collect();
        for i in 0..n {
            if is_candidate_clear(
                i,
                bufs.pos_x[i],
                bufs.pos_y[i],
                &bufs,
                config,
                &box_index,
                &obs_index,
            ) {
                continue;
            }
            let angle_shift = i % angles;
            let best_cand = find_clear_ring_candidate(
                i,
                bufs.anchor_x[i],
                bufs.anchor_y[i],
                angle_shift,
                &unit_dirs,
                fallback_mask,
                &bufs,
                config,
                &box_index,
                &obs_index,
            )
            .or_else(|| {
                find_clear_ring_candidate(
                    i,
                    bufs.pos_x[i],
                    bufs.pos_y[i],
                    angle_shift,
                    &unit_dirs,
                    fallback_mask,
                    &bufs,
                    config,
                    &box_index,
                    &obs_index,
                )
            });
            if let Some((bx, by)) = best_cand {
                bufs.pos_x[i] = bx;
                bufs.pos_y[i] = by;
                box_index.relocate(i, bx, by);
            }
        }
    }

    let mut overlaps = 0usize;
    box_index.rebuild(&bufs.pos_x, &bufs.pos_y);
    box_index.visit_unique_pairs(n, |i, j| {
        if aabb_overlaps(
            bufs.pos_x[i],
            bufs.pos_y[i],
            bufs.half_w[i],
            bufs.half_h[i],
            bufs.pos_x[j],
            bufs.pos_y[j],
            bufs.half_w[j],
            bufs.half_h[j],
        ) {
            overlaps += 1;
        }
    });

    let mut point_overlaps = 0usize;
    if total_obs > 0 {
        for i in 0..n {
            obs_index.visit_candidates(bufs.pos_x[i], bufs.pos_y[i], |k| {
                if aabb_overlaps(
                    bufs.pos_x[i],
                    bufs.pos_y[i],
                    bufs.half_w[i],
                    bufs.half_h[i],
                    bufs.obs_x[k],
                    bufs.obs_y[k],
                    bufs.obs_hw[k],
                    bufs.obs_hh[k],
                ) {
                    point_overlaps += 1;
                }
                true
            });
        }
    }

    let mut positions = Vec::with_capacity(n * 2);
    for i in 0..n {
        positions.push(bufs.pos_x[i]);
        positions.push(bufs.pos_y[i]);
    }
    let (leader_segments, leader_indices) =
        build_leader_segments(anchors, &positions, box_sizes, config);

    Ok(RepelResult {
        positions,
        leader_segments,
        leader_indices,
        overlaps,
        point_overlaps,
        iterations: iterations_done,
    })
}
