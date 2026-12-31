//! Interior cell-lattice and global isotropic pattern stipple candidate generation.

use std::f64::consts::TAU;

use rayon::prelude::*;

use super::spatial_hash::{
    clamp_f64_to_i64, normalize_viewport_dims, splitmix64, splitmix64_f64,
    validate_viewport_bounds, viewport_inv_scales, EMPTY, MAX_FLAT_GRID_SIDE, SQRT_3_OVER_2,
};
use super::thinning::DEFAULT_THIN_SEED;
use super::{CellCandidatesResult, NclCurlyError};

const PARALLEL_CELL_CANDIDATE_THRESHOLD: usize = 4096;
const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const VIEWPORT_CLIP_EPS: f64 = 1e-6;
const BILINEAR_UV_EPS: f64 = 1e-6;
const MAX_PATTERN_BUCKETS: usize = MAX_FLAT_GRID_SIDE * MAX_FLAT_GRID_SIDE;

/// Global display-space stippling lattice mode for `placement="pattern"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatternMode {
    /// 60-degree close-packed hexagonal/triangular lattice (default).
    Hex,
    /// Rotated global integer lattice matching `NCAR/ncl` `SFNORM` (default 45 degrees).
    Ncl,
    /// Deterministic Bridson Poisson-disk / blue-noise sampling.
    Poisson,
}

impl PatternMode {
    /// Parse a pattern mode string (`"hex"`, `"ncl"`, `"poisson"`, or `"blue_noise"`).
    pub fn parse(value: &str) -> Result<Self, NclCurlyError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "hex" | "hexagonal" => Ok(Self::Hex),
            "ncl" | "sfnorm" => Ok(Self::Ncl),
            "poisson" | "blue_noise" | "blue-noise" => Ok(Self::Poisson),
            _ => Err(NclCurlyError::new(format!(
                "{value:?} is not a valid pattern; supported values are 'hex', 'ncl', 'poisson', 'blue_noise'"
            ))),
        }
    }
}

/// Configuration for global display-space pattern generation and clipping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatternConfig {
    /// Rotation angle in degrees (`None` uses `0.0` for `Hex` and `45.0` for `Ncl`).
    pub angle_deg: Option<f64>,
    /// Deterministic PRNG seed for `PatternMode::Poisson`.
    pub seed: u64,
    /// Number of Bridson annulus attempts per active sample.
    pub poisson_attempts: u32,
    /// Upper bound on generated lattice/Poisson candidate dots to prevent runaway allocations.
    pub max_candidates: usize,
    /// Viewport fraction span threshold triggering seam-torn quad checks.
    pub seam_viewport_frac: f64,
    /// Cell diagonal ratio vs. median cell diagonal above which oversized spans are dropped.
    pub seam_diag_ratio: f64,
}

impl Default for PatternConfig {
    fn default() -> Self {
        Self {
            angle_deg: None,
            seed: DEFAULT_THIN_SEED,
            poisson_attempts: 30,
            max_candidates: 4_000_000,
            seam_viewport_frac: 0.35,
            seam_diag_ratio: 8.0,
        }
    }
}

impl PatternConfig {
    /// Validate pattern configuration parameters.
    pub fn validate(self) -> Result<(), NclCurlyError> {
        if let Some(angle) = self.angle_deg {
            if !angle.is_finite() {
                return Err(NclCurlyError::new("angle must be a finite number"));
            }
        }
        if self.poisson_attempts == 0 {
            return Err(NclCurlyError::new("poisson_attempts must be >= 1"));
        }
        if self.max_candidates == 0 {
            return Err(NclCurlyError::new("max_candidates must be >= 1"));
        }
        if !self.seam_viewport_frac.is_finite() || self.seam_viewport_frac <= 0.0 {
            return Err(NclCurlyError::new(
                "seam_viewport_frac must be finite and positive",
            ));
        }
        if !self.seam_diag_ratio.is_finite() || self.seam_diag_ratio <= 0.0 {
            return Err(NclCurlyError::new(
                "seam_diag_ratio must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Packed `(sub_x, sub_y)` plan for a cell.
/// `(0, 0)` marks an invalid mapped cell that falls back to its single source point.
#[inline]
fn cell_subdivision_counts(mapped: &[f64], spacing: f64) -> (u8, u8) {
    let x0 = mapped[0];
    let y0 = mapped[1];
    let x1 = mapped[2];
    let y1 = mapped[3];
    let x2 = mapped[4];
    let y2 = mapped[5];
    let x3 = mapped[6];
    let y3 = mapped[7];

    if !x0.is_finite()
        || !y0.is_finite()
        || !x1.is_finite()
        || !y1.is_finite()
        || !x2.is_finite()
        || !y2.is_finite()
        || !x3.is_finite()
        || !y3.is_finite()
    {
        return (0, 0);
    }

    let min_x = x0.min(x1).min(x2.min(x3));
    let max_x = x0.max(x1).max(x2.max(x3));
    let min_y = y0.min(y1).min(y2.min(y3));
    let max_y = y0.max(y1).max(y2.max(y3));

    let raw_sub_x = ((max_x - min_x) / spacing).ceil();
    let raw_sub_y = ((max_y - min_y) / spacing).ceil();
    let sub_x = if !raw_sub_x.is_finite() || raw_sub_x < 1.0 {
        1u8
    } else if raw_sub_x > 12.0 {
        12u8
    } else {
        raw_sub_x as u8
    };
    let sub_y = if !raw_sub_y.is_finite() || raw_sub_y < 1.0 {
        1u8
    } else if raw_sub_y > 12.0 {
        12u8
    } else {
        raw_sub_y as u8
    };
    (sub_x, sub_y)
}

#[inline]
fn plan_count(plan: (u8, u8)) -> usize {
    if plan.0 == 0 {
        1
    } else {
        (plan.0 as usize) * (plan.1 as usize)
    }
}

#[inline]
fn fill_cell(
    cell: usize,
    plan: (u8, u8),
    corners: &[f64],
    source_points: &[f64],
    pts_out: &mut [f64],
    pos_out: &mut [usize],
) {
    let (sub_x, sub_y) = plan;
    if sub_x == 0 {
        pts_out[0] = source_points[cell * 2];
        pts_out[1] = source_points[cell * 2 + 1];
        pos_out[0] = cell;
        return;
    }

    let c = &corners[cell * 8..cell * 8 + 8];
    let c0x = c[0];
    let c0y = c[1];
    let c1x = c[2];
    let c1y = c[3];
    let c2x = c[4];
    let c2y = c[5];
    let c3x = c[6];
    let c3y = c[7];

    if sub_x == 1 && sub_y == 1 {
        pts_out[0] = 0.25 * (c0x + c1x + c2x + c3x);
        pts_out[1] = 0.25 * (c0y + c1y + c2y + c3y);
        pos_out[0] = cell;
        return;
    }

    let sx = sub_x as usize;
    let sy = sub_y as usize;
    let inv_sub_x = 1.0 / (sx as f64);
    let inv_sub_y = 1.0 / (sy as f64);

    let mut k = 0usize;
    for row in 0..sy {
        let vv = (row as f64 + 0.5) * inv_sub_y;
        let one_minus_v = 1.0 - vv;

        // Endpoints of this horizontal scanline at u = 0 and u = 1.
        let left_x = one_minus_v * c0x + vv * c3x;
        let left_y = one_minus_v * c0y + vv * c3y;
        let right_x = one_minus_v * c1x + vv * c2x;
        let right_y = one_minus_v * c1y + vv * c2y;

        let step_x = (right_x - left_x) * inv_sub_x;
        let step_y = (right_y - left_y) * inv_sub_x;
        let start_x = left_x + 0.5 * step_x;
        let start_y = left_y + 0.5 * step_y;

        for col in 0..sx {
            let fc = col as f64;
            pts_out[k * 2] = start_x + fc * step_x;
            pts_out[k * 2 + 1] = start_y + fc * step_y;
            pos_out[k] = cell;
            k += 1;
        }
    }
}

/// Expand selected scatter cells into interior stipple candidate lattices.
///
/// `corners` and `mapped_corners` have flat shape `(N, 4, 2)` and `source_points` has shape `(N, 2)`.
pub fn generate_cell_candidates(
    corners: &[f64],
    mapped_corners: &[f64],
    source_points: &[f64],
    spacing_frac: f64,
) -> Result<CellCandidatesResult, NclCurlyError> {
    if source_points.len() % 2 != 0 {
        return Err(NclCurlyError::new("source_points must have shape (N, 2)"));
    }
    let n_cells = source_points.len() / 2;
    let expected_corners = n_cells
        .checked_mul(8)
        .ok_or_else(|| NclCurlyError::new("corners dimensions overflow"))?;
    if corners.len() != expected_corners {
        return Err(NclCurlyError::new(
            "corners must have shape (N, 4, 2) matching source_points",
        ));
    }
    if mapped_corners.len() != expected_corners {
        return Err(NclCurlyError::new(
            "mapped_corners must have shape (N, 4, 2) matching source_points",
        ));
    }

    let spacing = if spacing_frac.is_finite() {
        spacing_frac.max(1e-6)
    } else {
        0.03
    };

    if n_cells == 0 {
        return Ok(CellCandidatesResult {
            candidate_points: Vec::new(),
            source_positions: Vec::new(),
        });
    }

    let mut cell_plans: Vec<(u8, u8)> = Vec::with_capacity(n_cells);

    if n_cells >= PARALLEL_CELL_CANDIDATE_THRESHOLD {
        // Single-pass plan + prefix sum construction.
        let mut offsets = Vec::with_capacity(n_cells + 1);
        let mut total_count = 0usize;
        offsets.push(0);
        for cell in 0..n_cells {
            let mapped = &mapped_corners[cell * 8..cell * 8 + 8];
            let plan = cell_subdivision_counts(mapped, spacing);
            cell_plans.push(plan);
            total_count += plan_count(plan);
            offsets.push(total_count);
        }

        let mut candidate_points = vec![0.0; total_count * 2];
        let mut source_positions = vec![0usize; total_count];
        let pts_ptr = candidate_points.as_mut_ptr() as usize;
        let pos_ptr = source_positions.as_mut_ptr() as usize;

        const CELL_CHUNK: usize = 256;
        cell_plans
            .par_chunks(CELL_CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, plan_chunk)| {
                let base_cell = chunk_idx * CELL_CHUNK;
                let chunk_start = offsets[base_cell];
                let chunk_end = offsets[base_cell + plan_chunk.len()];
                let chunk_total = chunk_end - chunk_start;
                // Safety: each chunk owns a strictly disjoint [chunk_start, chunk_end) range.
                let pts_chunk = unsafe {
                    std::slice::from_raw_parts_mut(
                        (pts_ptr as *mut f64).add(chunk_start * 2),
                        chunk_total * 2,
                    )
                };
                // Safety: each chunk owns a strictly disjoint [chunk_start, chunk_end) range.
                let pos_chunk = unsafe {
                    std::slice::from_raw_parts_mut(
                        (pos_ptr as *mut usize).add(chunk_start),
                        chunk_total,
                    )
                };

                let mut local_pos = 0usize;
                for (offset, &plan) in plan_chunk.iter().enumerate() {
                    let count = plan_count(plan);
                    fill_cell(
                        base_cell + offset,
                        plan,
                        corners,
                        source_points,
                        &mut pts_chunk[local_pos * 2..(local_pos + count) * 2],
                        &mut pos_chunk[local_pos..local_pos + count],
                    );
                    local_pos += count;
                }
            });

        return Ok(CellCandidatesResult {
            candidate_points,
            source_positions,
        });
    }

    let mut total_count = 0usize;
    for cell in 0..n_cells {
        let mapped = &mapped_corners[cell * 8..cell * 8 + 8];
        let plan = cell_subdivision_counts(mapped, spacing);
        cell_plans.push(plan);
        total_count += plan_count(plan);
    }

    let mut candidate_points = vec![0.0; total_count * 2];
    let mut source_positions = vec![0usize; total_count];
    let mut out_pos = 0usize;
    for (cell, &plan) in cell_plans.iter().enumerate() {
        let count = plan_count(plan);
        fill_cell(
            cell,
            plan,
            corners,
            source_points,
            &mut candidate_points[out_pos * 2..(out_pos + count) * 2],
            &mut source_positions[out_pos..out_pos + count],
        );
        out_pos += count;
    }

    Ok(CellCandidatesResult {
        candidate_points,
        source_positions,
    })
}

#[derive(Clone, Copy)]
struct PatternCell {
    orig_idx: usize,
    disp: [f64; 8],
    data: [f64; 8],
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    diag_sq: f64,
}

#[derive(Clone, Copy)]
struct CellBucketEntry {
    cell_idx: u32,
    next: u32,
}

struct DisplayCellIndex {
    cells: Vec<PatternCell>,
    heads: Vec<u32>,
    entries: Vec<CellBucketEntry>,
    nx_buckets: usize,
    ny_buckets: usize,
    origin_x: f64,
    origin_y: f64,
    inv_bw: f64,
    inv_bh: f64,
    aabb_xmin: f64,
    aabb_xmax: f64,
    aabb_ymin: f64,
    aabb_ymax: f64,
}

#[inline(always)]
fn cross2(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    ax * by - ay * bx
}

#[inline(always)]
fn point_on_segment(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> bool {
    let abx = bx - ax;
    let aby = by - ay;
    let seg_sq = abx * abx + aby * aby;
    if seg_sq <= 1e-24 {
        return false;
    }
    let apx = px - ax;
    let apy = py - ay;
    let cross = cross2(abx, aby, apx, apy);
    if cross * cross > 1e-20 * seg_sq * seg_sq {
        return false;
    }
    let dot = apx * abx + apy * aby;
    let tol = 1e-12 * seg_sq;
    dot >= -tol && dot <= seg_sq + tol
}

#[inline]
fn point_in_quad(px: f64, py: f64, d: &[f64; 8]) -> bool {
    let mut inside = false;
    let mut j = 3usize;
    for i in 0..4usize {
        let xi = d[i * 2];
        let yi = d[i * 2 + 1];
        let xj = d[j * 2];
        let yj = d[j * 2 + 1];
        if point_on_segment(px, py, xi, yi, xj, yj) {
            return true;
        }
        if (yi > py) != (yj > py) {
            let x_int = (xj - xi) * (py - yi) / (yj - yi) + xi;
            if px < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

#[inline(always)]
fn solve_u_for_v(
    rx: f64,
    ry: f64,
    e1x: f64,
    e1y: f64,
    e2x: f64,
    e2y: f64,
    e3x: f64,
    e3y: f64,
    v: f64,
) -> Option<f64> {
    let denom_x = e1x + v * e3x;
    let denom_y = e1y + v * e3y;
    if denom_x.abs() >= denom_y.abs() {
        if denom_x.abs() <= 1e-18 {
            return None;
        }
        Some((rx - v * e2x) / denom_x)
    } else {
        if denom_y.abs() <= 1e-18 {
            return None;
        }
        Some((ry - v * e2y) / denom_y)
    }
}

#[inline(always)]
fn clamp_unit_uv(u: f64, v: f64) -> Option<(f64, f64)> {
    if u.is_finite()
        && v.is_finite()
        && (-BILINEAR_UV_EPS..=1.0 + BILINEAR_UV_EPS).contains(&u)
        && (-BILINEAR_UV_EPS..=1.0 + BILINEAR_UV_EPS).contains(&v)
    {
        Some((u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)))
    } else {
        None
    }
}

/// Invert bilinear map `P(u, v) = (1-u)(1-v)d0 + u(1-v)d1 + uv d2 + (1-u)v d3`.
#[inline]
fn invert_bilinear_quad(px: f64, py: f64, d: &[f64; 8]) -> Option<(f64, f64)> {
    let d0x = d[0];
    let d0y = d[1];
    let e1x = d[2] - d0x;
    let e1y = d[3] - d0y;
    let e2x = d[6] - d0x;
    let e2y = d[7] - d0y;
    let e3x = d0x - d[2] + d[4] - d[6];
    let e3y = d0y - d[3] + d[5] - d[7];
    let rx = px - d0x;
    let ry = py - d0y;

    let scale_sq = (e1x * e1x + e1y * e1y + e2x * e2x + e2y * e2y).max(1e-24);
    let e3_sq = e3x * e3x + e3y * e3y;

    // True parallelogram / affine fast path (e3 == 0).
    if e3_sq <= 1e-24 * scale_sq {
        let det = cross2(e1x, e1y, e2x, e2y);
        if det.abs() <= 1e-24 {
            return None;
        }
        let inv_det = 1.0 / det;
        let u = cross2(rx, ry, e2x, e2y) * inv_det;
        let v = cross2(e1x, e1y, rx, ry) * inv_det;
        return clamp_unit_uv(u, v);
    }

    let a_coef = cross2(e2x, e2y, e3x, e3y);
    let b_coef = cross2(e2x, e2y, e1x, e1y) - cross2(rx, ry, e3x, e3y);
    let c_coef = -cross2(rx, ry, e1x, e1y);

    // Degenerate linear case when e3 != 0 is parallel to e2 (vertical trapezoid):
    // solve b_coef * v + c_coef = 0 directly instead of dropping e3.
    if a_coef.abs() <= 1e-15 * scale_sq {
        if b_coef.abs() <= 1e-24 {
            return None;
        }
        let v = -c_coef / b_coef;
        let u = solve_u_for_v(rx, ry, e1x, e1y, e2x, e2y, e3x, e3y, v)?;
        return clamp_unit_uv(u, v);
    }

    let mut disc = b_coef * b_coef - 4.0 * a_coef * c_coef;
    if disc < 0.0 {
        if disc > -1e-12 * b_coef * b_coef {
            disc = 0.0;
        } else {
            return None;
        }
    }
    let sqrt_d = disc.sqrt();
    let q = if b_coef >= 0.0 {
        -0.5 * (b_coef + sqrt_d)
    } else {
        -0.5 * (b_coef - sqrt_d)
    };
    let v1 = q / a_coef;
    let v2 = if q.abs() > 0.0 { c_coef / q } else { v1 };

    let mut best: Option<(f64, f64, f64)> = None;
    for v in [v1, v2] {
        if !v.is_finite() {
            continue;
        }
        if let Some(u) = solve_u_for_v(rx, ry, e1x, e1y, e2x, e2y, e3x, e3y, v) {
            if !u.is_finite() {
                continue;
            }
            let dv = if v < 0.0 {
                -v
            } else if v > 1.0 {
                v - 1.0
            } else {
                0.0
            };
            let du = if u < 0.0 {
                -u
            } else if u > 1.0 {
                u - 1.0
            } else {
                0.0
            };
            let err = du + dv;
            if best.is_none_or(|(_, _, prev_err)| err < prev_err) {
                best = Some((u, v, err));
            }
        }
    }
    let (u, v, err) = best?;
    if err <= BILINEAR_UV_EPS {
        clamp_unit_uv(u, v)
    } else {
        None
    }
}

#[inline(always)]
fn eval_bilinear_data(data: &[f64; 8], u: f64, v: f64) -> (f64, f64) {
    let om_u = 1.0 - u;
    let om_v = 1.0 - v;
    let w0 = om_u * om_v;
    let w1 = u * om_v;
    let w2 = u * v;
    let w3 = om_u * v;
    let x = w0 * data[0] + w1 * data[2] + w2 * data[4] + w3 * data[6];
    let y = w0 * data[1] + w1 * data[3] + w2 * data[5] + w3 * data[7];
    (x, y)
}

impl DisplayCellIndex {
    fn build(
        corners: &[f64],
        display_corners: &[f64],
        n_cells: usize,
        viewport_x0: f64,
        viewport_y0: f64,
        inv_span: f64,
        norm_w: f64,
        norm_h: f64,
        config: PatternConfig,
    ) -> Option<Self> {
        let vp_min_x = -VIEWPORT_CLIP_EPS;
        let vp_max_x = norm_w + VIEWPORT_CLIP_EPS;
        let vp_min_y = -VIEWPORT_CLIP_EPS;
        let vp_max_y = norm_h + VIEWPORT_CLIP_EPS;

        let mut candidates: Vec<PatternCell> = Vec::with_capacity(n_cells);
        for orig_idx in 0..n_cells {
            let base = orig_idx * 8;
            let data = [
                corners[base],
                corners[base + 1],
                corners[base + 2],
                corners[base + 3],
                corners[base + 4],
                corners[base + 5],
                corners[base + 6],
                corners[base + 7],
            ];
            if !data.iter().all(|v| v.is_finite()) {
                continue;
            }
            let disp = [
                (display_corners[base] - viewport_x0) * inv_span,
                (display_corners[base + 1] - viewport_y0) * inv_span,
                (display_corners[base + 2] - viewport_x0) * inv_span,
                (display_corners[base + 3] - viewport_y0) * inv_span,
                (display_corners[base + 4] - viewport_x0) * inv_span,
                (display_corners[base + 5] - viewport_y0) * inv_span,
                (display_corners[base + 6] - viewport_x0) * inv_span,
                (display_corners[base + 7] - viewport_y0) * inv_span,
            ];
            if !disp.iter().all(|v| v.is_finite()) {
                continue;
            }
            let min_x = disp[0].min(disp[2]).min(disp[4].min(disp[6]));
            let max_x = disp[0].max(disp[2]).max(disp[4].max(disp[6]));
            let min_y = disp[1].min(disp[3]).min(disp[5].min(disp[7]));
            let max_y = disp[1].max(disp[3]).max(disp[5].max(disp[7]));
            if max_x < vp_min_x || min_x > vp_max_x || max_y < vp_min_y || min_y > vp_max_y {
                continue;
            }
            let span_x = max_x - min_x;
            let span_y = max_y - min_y;
            let diag_sq = span_x * span_x + span_y * span_y;
            candidates.push(PatternCell {
                orig_idx,
                disp,
                data,
                min_x,
                max_x,
                min_y,
                max_y,
                diag_sq,
            });
        }

        if candidates.is_empty() {
            return None;
        }

        // Guard against seam-torn projected cells (e.g., antimeridian wrap on global maps).
        if candidates.len() >= 4 {
            let mut diags: Vec<f64> = candidates.iter().map(|c| c.diag_sq).collect();
            let mid = diags.len() / 2;
            let (_, &mut median_diag_sq, _) =
                diags.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
            if median_diag_sq.is_finite() && median_diag_sq > 0.0 {
                let ratio_sq_limit = config.seam_diag_ratio * config.seam_diag_ratio;
                let max_diag_sq = ratio_sq_limit * median_diag_sq;
                let span_x_limit = config.seam_viewport_frac * norm_w;
                let span_y_limit = config.seam_viewport_frac * norm_h;
                candidates.retain(|c| {
                    let wide =
                        (c.max_x - c.min_x) > span_x_limit || (c.max_y - c.min_y) > span_y_limit;
                    !(wide && c.diag_sq > max_diag_sq)
                });
            }
        }

        if candidates.is_empty() {
            return None;
        }

        let mut aabb_xmin = f64::INFINITY;
        let mut aabb_xmax = f64::NEG_INFINITY;
        let mut aabb_ymin = f64::INFINITY;
        let mut aabb_ymax = f64::NEG_INFINITY;
        for c in &candidates {
            aabb_xmin = aabb_xmin.min(c.min_x);
            aabb_xmax = aabb_xmax.max(c.max_x);
            aabb_ymin = aabb_ymin.min(c.min_y);
            aabb_ymax = aabb_ymax.max(c.max_y);
        }
        aabb_xmin = aabb_xmin.max(vp_min_x);
        aabb_xmax = aabb_xmax.min(vp_max_x);
        aabb_ymin = aabb_ymin.max(vp_min_y);
        aabb_ymax = aabb_ymax.min(vp_max_y);
        if aabb_xmin > aabb_xmax || aabb_ymin > aabb_ymax {
            return None;
        }

        let aw = (aabb_xmax - aabb_xmin).max(1e-12);
        let ah = (aabb_ymax - aabb_ymin).max(1e-12);
        let target_buckets = (candidates.len().saturating_mul(4)).clamp(16, MAX_PATTERN_BUCKETS);
        let aspect = (aw / ah).clamp(1e-3, 1e3);
        let mut nx_buckets =
            ((target_buckets as f64 * aspect).sqrt().round() as usize).clamp(1, MAX_FLAT_GRID_SIDE);
        let mut ny_buckets =
            ((target_buckets as f64 / aspect).sqrt().round() as usize).clamp(1, MAX_FLAT_GRID_SIDE);
        while nx_buckets * ny_buckets > MAX_PATTERN_BUCKETS {
            if nx_buckets >= ny_buckets {
                nx_buckets = (nx_buckets - 1).max(1);
            } else {
                ny_buckets = (ny_buckets - 1).max(1);
            }
        }

        let bw = aw / nx_buckets as f64;
        let bh = ah / ny_buckets as f64;
        let inv_bw = 1.0 / bw;
        let inv_bh = 1.0 / bh;
        let mut heads = vec![EMPTY; nx_buckets * ny_buckets];
        let mut entries: Vec<CellBucketEntry> = Vec::with_capacity(candidates.len() * 2);

        let max_bx = (nx_buckets - 1) as i64;
        let max_by = (ny_buckets - 1) as i64;
        for (idx, c) in candidates.iter().enumerate() {
            let bx0 = clamp_f64_to_i64(((c.min_x - aabb_xmin) * inv_bw).floor()).clamp(0, max_bx)
                as usize;
            let bx1 = clamp_f64_to_i64(((c.max_x - aabb_xmin) * inv_bw).floor()).clamp(0, max_bx)
                as usize;
            let by0 = clamp_f64_to_i64(((c.min_y - aabb_ymin) * inv_bh).floor()).clamp(0, max_by)
                as usize;
            let by1 = clamp_f64_to_i64(((c.max_y - aabb_ymin) * inv_bh).floor()).clamp(0, max_by)
                as usize;
            let cell_idx = idx as u32;
            for by in by0..=by1 {
                let row_off = by * nx_buckets;
                for bx in bx0..=bx1 {
                    let b = row_off + bx;
                    let prev = heads[b];
                    heads[b] = entries.len() as u32;
                    entries.push(CellBucketEntry {
                        cell_idx,
                        next: prev,
                    });
                }
            }
        }

        Some(Self {
            cells: candidates,
            heads,
            entries,
            nx_buckets,
            ny_buckets,
            origin_x: aabb_xmin,
            origin_y: aabb_ymin,
            inv_bw,
            inv_bh,
            aabb_xmin,
            aabb_xmax,
            aabb_ymin,
            aabb_ymax,
        })
    }

    #[inline]
    fn clip_point(&self, px: f64, py: f64) -> Option<(f64, f64, usize)> {
        if px < self.aabb_xmin - VIEWPORT_CLIP_EPS
            || px > self.aabb_xmax + VIEWPORT_CLIP_EPS
            || py < self.aabb_ymin - VIEWPORT_CLIP_EPS
            || py > self.aabb_ymax + VIEWPORT_CLIP_EPS
        {
            return None;
        }
        let max_bx = (self.nx_buckets - 1) as i64;
        let max_by = (self.ny_buckets - 1) as i64;
        let bx = clamp_f64_to_i64(((px - self.origin_x) * self.inv_bw).floor()).clamp(0, max_bx)
            as usize;
        let by = clamp_f64_to_i64(((py - self.origin_y) * self.inv_bh).floor()).clamp(0, max_by)
            as usize;
        let mut cur = self.heads[by * self.nx_buckets + bx];
        while cur != EMPTY {
            let entry = self.entries[cur as usize];
            let cell = &self.cells[entry.cell_idx as usize];
            if px >= cell.min_x - VIEWPORT_CLIP_EPS
                && px <= cell.max_x + VIEWPORT_CLIP_EPS
                && py >= cell.min_y - VIEWPORT_CLIP_EPS
                && py <= cell.max_y + VIEWPORT_CLIP_EPS
            {
                let d = &cell.disp;
                if point_in_quad(px, py, d) {
                    if let Some((u, v)) = invert_bilinear_quad(px, py, d) {
                        let (xd, yd) = eval_bilinear_data(&cell.data, u, v);
                        if xd.is_finite() && yd.is_finite() {
                            return Some((xd, yd, cell.orig_idx));
                        }
                    }
                }
            }
            cur = entry.next;
        }
        None
    }
}

fn check_candidate_budget(
    cols_est: f64,
    rows_est: f64,
    max_candidates: usize,
) -> Result<(), NclCurlyError> {
    if !cols_est.is_finite()
        || !rows_est.is_finite()
        || cols_est < 0.0
        || rows_est < 0.0
        || cols_est * rows_est > max_candidates as f64
    {
        return Err(NclCurlyError::new(format!(
            "pattern spacing generates too many candidate dots (exceeds max_candidates={max_candidates}); increase distance or lower density"
        )));
    }
    Ok(())
}

fn emit_hex_pattern(
    index: &DisplayCellIndex,
    spacing: f64,
    angle_deg: f64,
    max_candidates: usize,
    out_pts: &mut Vec<f64>,
    out_pos: &mut Vec<usize>,
) -> Result<(), NclCurlyError> {
    let dy = SQRT_3_OVER_2 * spacing;
    let inv_spacing = 1.0 / spacing;
    let inv_dy = 1.0 / dy;

    if angle_deg == 0.0 {
        let row_min = clamp_f64_to_i64((index.aabb_ymin * inv_dy).floor()).saturating_sub(1);
        let row_max = clamp_f64_to_i64((index.aabb_ymax * inv_dy).ceil()).saturating_add(1);
        let col_min_base =
            clamp_f64_to_i64((index.aabb_xmin * inv_spacing).floor()).saturating_sub(2);
        let col_max_base =
            clamp_f64_to_i64((index.aabb_xmax * inv_spacing).ceil()).saturating_add(2);

        let n_rows = (row_max as f64 - row_min as f64) + 1.0;
        let n_cols = (col_max_base as f64 - col_min_base as f64) + 1.0;
        check_candidate_budget(n_cols, n_rows, max_candidates)?;

        for row in row_min..=row_max {
            let shift = if row.rem_euclid(2) != 0 { 0.5 } else { 0.0 };
            let py = row as f64 * dy;
            if py < index.aabb_ymin - VIEWPORT_CLIP_EPS || py > index.aabb_ymax + VIEWPORT_CLIP_EPS
            {
                continue;
            }
            let c0 =
                clamp_f64_to_i64((index.aabb_xmin * inv_spacing - shift).floor()).saturating_sub(1);
            let c1 =
                clamp_f64_to_i64((index.aabb_xmax * inv_spacing - shift).ceil()).saturating_add(1);
            for col in c0..=c1 {
                let px = (col as f64 + shift) * spacing;
                if let Some((xd, yd, pos)) = index.clip_point(px, py) {
                    out_pts.push(xd);
                    out_pts.push(yd);
                    out_pos.push(pos);
                }
            }
        }
        return Ok(());
    }

    let rad = angle_deg.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let corners = [
        (index.aabb_xmin, index.aabb_ymin),
        (index.aabb_xmax, index.aabb_ymin),
        (index.aabb_xmax, index.aabb_ymax),
        (index.aabb_xmin, index.aabb_ymax),
    ];
    let mut lx_min = f64::INFINITY;
    let mut lx_max = f64::NEG_INFINITY;
    let mut ly_min = f64::INFINITY;
    let mut ly_max = f64::NEG_INFINITY;
    for (cx, cy) in corners {
        let lx = cos_a * cx + sin_a * cy;
        let ly = -sin_a * cx + cos_a * cy;
        lx_min = lx_min.min(lx);
        lx_max = lx_max.max(lx);
        ly_min = ly_min.min(ly);
        ly_max = ly_max.max(ly);
    }
    let row_min = clamp_f64_to_i64((ly_min * inv_dy).floor()).saturating_sub(1);
    let row_max = clamp_f64_to_i64((ly_max * inv_dy).ceil()).saturating_add(1);
    let col_min = clamp_f64_to_i64((lx_min * inv_spacing).floor()).saturating_sub(2);
    let col_max = clamp_f64_to_i64((lx_max * inv_spacing).ceil()).saturating_add(2);
    check_candidate_budget(
        (col_max as f64 - col_min as f64) + 1.0,
        (row_max as f64 - row_min as f64) + 1.0,
        max_candidates,
    )?;

    for row in row_min..=row_max {
        let shift = if row.rem_euclid(2) != 0 { 0.5 } else { 0.0 };
        let ly = row as f64 * dy;
        for col in col_min..=col_max {
            let lx = (col as f64 + shift) * spacing;
            let px = cos_a * lx - sin_a * ly;
            let py = sin_a * lx + cos_a * ly;
            if let Some((xd, yd, pos)) = index.clip_point(px, py) {
                out_pts.push(xd);
                out_pts.push(yd);
                out_pos.push(pos);
            }
        }
    }
    Ok(())
}

/// Emit rotated global integer lattice matching `NCAR/ncl` `SFNORM`:
/// `u = xco * dfb + yco * spj`, `v = yco * dfb - xco * spj`.
fn emit_ncl_sfnorm_pattern(
    index: &DisplayCellIndex,
    spacing: f64,
    angle_deg: f64,
    max_candidates: usize,
    out_pts: &mut Vec<f64>,
    out_pos: &mut Vec<usize>,
) -> Result<(), NclCurlyError> {
    let rad = angle_deg.to_radians();
    let xco = rad.cos();
    let yco = rad.sin();
    let inv_spacing = 1.0 / spacing;
    let corners = [
        (index.aabb_xmin, index.aabb_ymin),
        (index.aabb_xmax, index.aabb_ymin),
        (index.aabb_xmax, index.aabb_ymax),
        (index.aabb_xmin, index.aabb_ymax),
    ];
    let mut isp_min_f = f64::INFINITY;
    let mut isp_max_f = f64::NEG_INFINITY;
    let mut jsp_min_f = f64::INFINITY;
    let mut jsp_max_f = f64::NEG_INFINITY;
    for (cx, cy) in corners {
        let dfb_i = (xco * cx + yco * cy) * inv_spacing;
        let spj_j = (yco * cx - xco * cy) * inv_spacing;
        isp_min_f = isp_min_f.min(dfb_i);
        isp_max_f = isp_max_f.max(dfb_i);
        jsp_min_f = jsp_min_f.min(spj_j);
        jsp_max_f = jsp_max_f.max(spj_j);
    }

    let isp_min = clamp_f64_to_i64(isp_min_f.floor()).saturating_sub(1);
    let isp_max = clamp_f64_to_i64(isp_max_f.ceil()).saturating_add(1);
    let jsp_min = clamp_f64_to_i64(jsp_min_f.floor()).saturating_sub(1);
    let jsp_max = clamp_f64_to_i64(jsp_max_f.ceil()).saturating_add(1);

    check_candidate_budget(
        (isp_max as f64 - isp_min as f64) + 1.0,
        (jsp_max as f64 - jsp_min as f64) + 1.0,
        max_candidates,
    )?;

    for jsp in jsp_min..=jsp_max {
        let spj = jsp as f64 * spacing;
        let yco_spj = yco * spj;
        let xco_spj = xco * spj;
        for isp in isp_min..=isp_max {
            let dfb = isp as f64 * spacing;
            let px = xco * dfb + yco_spj;
            let py = yco * dfb - xco_spj;
            if let Some((xd, yd, pos)) = index.clip_point(px, py) {
                out_pts.push(xd);
                out_pts.push(yd);
                out_pos.push(pos);
            }
        }
    }
    Ok(())
}

/// Deterministic Bridson Poisson-disk sampler over the full isotropic viewport `[0, norm_w] x [0, norm_h]`.
fn emit_poisson_pattern(
    index: &DisplayCellIndex,
    norm_w: f64,
    norm_h: f64,
    spacing: f64,
    config: PatternConfig,
    out_pts: &mut Vec<f64>,
    out_pos: &mut Vec<usize>,
) -> Result<(), NclCurlyError> {
    let est_w = norm_w / spacing + 2.0;
    let est_h = norm_h / spacing + 2.0;
    check_candidate_budget(est_w * 2.0, est_h, config.max_candidates)?;

    let cell_size = spacing * INV_SQRT_2;
    let inv_cell = 1.0 / cell_size;
    let gw = (norm_w * inv_cell).ceil() as usize + 1;
    let gh = (norm_h * inv_cell).ceil() as usize + 1;
    let grid_len = gw
        .checked_mul(gh)
        .filter(|&len| len <= config.max_candidates.saturating_mul(4))
        .ok_or_else(|| {
            NclCurlyError::new(format!(
                "poisson grid exceeds budget (max_candidates={}); increase distance or lower density",
                config.max_candidates
            ))
        })?;

    let mut grid = vec![EMPTY; grid_len];
    let mut samples: Vec<(f64, f64)> = Vec::new();
    let mut active: Vec<u32> = Vec::new();
    let r_sq = spacing * spacing;
    let mut rng = config.seed;
    let attempts = config.poisson_attempts;

    let first_x = splitmix64_f64(&mut rng) * norm_w;
    let first_y = splitmix64_f64(&mut rng) * norm_h;
    let gx0 = ((first_x * inv_cell).floor() as usize).min(gw - 1);
    let gy0 = ((first_y * inv_cell).floor() as usize).min(gh - 1);
    grid[gy0 * gw + gx0] = 0;
    samples.push((first_x, first_y));
    active.push(0);

    let gw_i = gw as i64;
    let gh_i = gh as i64;
    while !active.is_empty() {
        let pick = (splitmix64(&mut rng) as usize) % active.len();
        let base_idx = active[pick] as usize;
        let (bx, by) = samples[base_idx];
        let mut found = false;

        for _ in 0..attempts {
            let radius = spacing * (1.0 + 3.0 * splitmix64_f64(&mut rng)).sqrt();
            let theta = TAU * splitmix64_f64(&mut rng);
            let cx = bx + radius * theta.cos();
            let cy = by + radius * theta.sin();
            if cx < 0.0 || cx > norm_w || cy < 0.0 || cy > norm_h {
                continue;
            }
            let cgx = ((cx * inv_cell).floor() as i64).clamp(0, gw_i - 1);
            let cgy = ((cy * inv_cell).floor() as i64).clamp(0, gh_i - 1);
            let x_lo = (cgx - 2).max(0) as usize;
            let x_hi = (cgx + 2).min(gw_i - 1) as usize;
            let y_lo = (cgy - 2).max(0) as usize;
            let y_hi = (cgy + 2).min(gh_i - 1) as usize;

            let mut clear = true;
            'neighbor: for ny in y_lo..=y_hi {
                let row_off = ny * gw;
                for nx in x_lo..=x_hi {
                    let s_idx = grid[row_off + nx];
                    if s_idx != EMPTY {
                        let (sx, sy) = samples[s_idx as usize];
                        let dx = cx - sx;
                        let dy = cy - sy;
                        if dx * dx + dy * dy < r_sq {
                            clear = false;
                            break 'neighbor;
                        }
                    }
                }
            }

            if clear {
                let new_id = samples.len() as u32;
                if samples.len() >= config.max_candidates {
                    return Err(NclCurlyError::new(format!(
                        "poisson pattern exceeded max_candidates={}; increase distance or lower density",
                        config.max_candidates
                    )));
                }
                samples.push((cx, cy));
                active.push(new_id);
                grid[(cgy as usize) * gw + (cgx as usize)] = new_id;
                found = true;
                break;
            }
        }

        if !found {
            active.swap_remove(pick);
        }
    }

    for (px, py) in samples {
        if let Some((xd, yd, pos)) = index.clip_point(px, py) {
            out_pts.push(xd);
            out_pts.push(yd);
            out_pos.push(pos);
        }
    }
    Ok(())
}

/// Generate global isotropic stipple dots clipped against display-space cell quads.
///
/// `corners` and `display_corners` have flat shape `(N, 4, 2)`.
#[expect(
    clippy::too_many_arguments,
    reason = "public stipple candidate API exposes flat corner, viewport, and pattern parameters for FFI callers"
)]
pub fn generate_pattern_candidates(
    corners: &[f64],
    display_corners: &[f64],
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
    spacing_frac: f64,
    mode: PatternMode,
    config: PatternConfig,
) -> Result<CellCandidatesResult, NclCurlyError> {
    if corners.len() % 8 != 0 {
        return Err(NclCurlyError::new("corners must have shape (N, 4, 2)"));
    }
    if display_corners.len() != corners.len() {
        return Err(NclCurlyError::new(
            "display_corners must have shape (N, 4, 2) matching corners",
        ));
    }
    if !spacing_frac.is_finite() || spacing_frac <= 0.0 {
        return Err(NclCurlyError::new(
            "spacing_frac must be finite and positive",
        ));
    }
    config.validate()?;
    validate_viewport_bounds(viewport_x0, viewport_y0, viewport_width, viewport_height)?;

    let n_cells = corners.len() / 8;
    if n_cells == 0 {
        return Ok(CellCandidatesResult {
            candidate_points: Vec::new(),
            source_positions: Vec::new(),
        });
    }

    let (width, height) = normalize_viewport_dims(viewport_width, viewport_height);
    let (inv_span, _) = viewport_inv_scales(width, height, true);
    let norm_w = width * inv_span;
    let norm_h = height * inv_span;
    let spacing = spacing_frac.max(1e-6);

    let Some(index) = DisplayCellIndex::build(
        corners,
        display_corners,
        n_cells,
        viewport_x0,
        viewport_y0,
        inv_span,
        norm_w,
        norm_h,
        config,
    ) else {
        return Ok(CellCandidatesResult {
            candidate_points: Vec::new(),
            source_positions: Vec::new(),
        });
    };

    let mut out_pts: Vec<f64> = Vec::new();
    let mut out_pos: Vec<usize> = Vec::new();
    match mode {
        PatternMode::Hex => {
            let angle = config.angle_deg.unwrap_or(0.0);
            emit_hex_pattern(
                &index,
                spacing,
                angle,
                config.max_candidates,
                &mut out_pts,
                &mut out_pos,
            )?;
        }
        PatternMode::Ncl => {
            let angle = config.angle_deg.unwrap_or(45.0);
            emit_ncl_sfnorm_pattern(
                &index,
                spacing,
                angle,
                config.max_candidates,
                &mut out_pts,
                &mut out_pos,
            )?;
        }
        PatternMode::Poisson => {
            emit_poisson_pattern(
                &index,
                norm_w,
                norm_h,
                spacing,
                config,
                &mut out_pts,
                &mut out_pos,
            )?;
        }
    }

    Ok(CellCandidatesResult {
        candidate_points: out_pts,
        source_positions: out_pos,
    })
}
