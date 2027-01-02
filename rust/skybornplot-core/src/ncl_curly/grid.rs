//! Regular-grid bilinear sampling, display-cell validity, and Jacobian evaluation.

use crate::common::parallel::{
    for_each_chunks_mut, for_each_chunks_mut_2, for_each_chunks_mut_3, map_tasks,
};

use super::{fast_hypot, NclCurlyError, SampleDisplayGridResult, DEFAULT_POLAR_LAT_LIMIT_DEG};

const PARALLEL_SAMPLE_THRESHOLD: usize = 2048;
pub(crate) const PARALLEL_CELL_VALID_THRESHOLD: usize = 4096;
const SEAM_RATIO_LIMIT: f64 = 12.0;
const SEAM_RATIO_LIMIT_SQ: f64 = SEAM_RATIO_LIMIT * SEAM_RATIO_LIMIT;
const SEAM_VIEWPORT_FRAC_SQ: f64 = 0.15 * 0.15;
// Dimensionless numerical conditioning floors (relative to Jacobian/vector scales and cos(lat) pole guard).
const RELATIVE_JACOBIAN_DET_EPS: f64 = 1e-12;
const RELATIVE_TANGENT_NORM_EPS: f64 = 1e-12;
const COS_LAT_POLE_EPS: f64 = 1e-6;

/// Validate a 2x2 display-to-data Jacobian using the scale-invariant column-norm product
/// `|det| > RELATIVE_JACOBIAN_DET_EPS * ||J_x|| * ||J_y||` (invariant under independent
/// anisotropic rescaling of the x and y axes). Returns `Some(det)` when well-conditioned.
#[inline(always)]
pub(super) fn jacobian_det_is_valid(j00: f64, j01: f64, j10: f64, j11: f64) -> Option<f64> {
    let det = j00 * j11 - j01 * j10;
    let c1 = fast_hypot(j00, j10);
    let c2 = fast_hypot(j01, j11);
    let scale = c1 * c2;
    if !det.is_finite()
        || !c1.is_finite()
        || !c2.is_finite()
        || !scale.is_finite()
        || c1 <= 0.0
        || c2 <= 0.0
        || scale <= 0.0
        || det.abs() <= RELATIVE_JACOBIAN_DET_EPS * scale
    {
        None
    } else {
        Some(det)
    }
}

#[derive(Clone, Copy)]
pub(super) struct GridInfo {
    pub(super) nx: usize,
    pub(super) ny: usize,
    pub(super) cyclic_x: bool,
    pub(super) geographic_cos_lat: bool,
    pub(super) polar_lat_limit_deg: f64,
    x_origin: f64,
    y_origin: f64,
    inv_dx: f64,
    inv_dy: f64,
    max_x_index: f64,
    max_y_index: f64,
    max_cell_x: f64,
    max_cell_y: f64,
}

impl GridInfo {
    #[inline]
    pub(super) fn new(
        ny: usize,
        nx: usize,
        x_origin: f64,
        y_origin: f64,
        dx: f64,
        dy: f64,
        cyclic_x: bool,
    ) -> Option<Self> {
        if !x_origin.is_finite()
            || !y_origin.is_finite()
            || !dx.is_finite()
            || dx <= 0.0
            || !dy.is_finite()
            || dy <= 0.0
        {
            return None;
        }
        let inv_dx = 1.0 / dx;
        let inv_dy = 1.0 / dy;
        if !inv_dx.is_finite() || !inv_dy.is_finite() {
            return None;
        }
        Some(Self {
            nx,
            ny,
            cyclic_x,
            geographic_cos_lat: false,
            polar_lat_limit_deg: DEFAULT_POLAR_LAT_LIMIT_DEG,
            x_origin,
            y_origin,
            inv_dx,
            inv_dy,
            max_x_index: nx.saturating_sub(1) as f64,
            max_y_index: ny.saturating_sub(1) as f64,
            max_cell_x: nx.saturating_sub(2) as f64,
            max_cell_y: ny.saturating_sub(2) as f64,
        })
    }

    #[inline]
    pub(super) fn with_geographic(
        mut self,
        geographic_cos_lat: bool,
        polar_lat_limit_deg: f64,
    ) -> Result<Self, NclCurlyError> {
        if !polar_lat_limit_deg.is_finite()
            || polar_lat_limit_deg <= 0.0
            || polar_lat_limit_deg > 90.0
        {
            return Err(NclCurlyError::new(
                "polar_lat_limit_deg must be finite and in (0, 90]",
            ));
        }
        self.geographic_cos_lat = geographic_cos_lat;
        self.polar_lat_limit_deg = polar_lat_limit_deg;
        Ok(self)
    }

    #[inline]
    pub(super) fn cell_nx(&self) -> usize {
        if self.cyclic_x {
            self.nx
        } else {
            self.nx.saturating_sub(1)
        }
    }

    #[inline]
    pub(super) fn resolve_cell_x(
        &self,
        x: f64,
        clamp_last_node: bool,
    ) -> Option<(usize, usize, f64)> {
        if self.nx == 0 || !x.is_finite() {
            return None;
        }
        let xi = (x - self.x_origin) * self.inv_dx;
        if !xi.is_finite() {
            return None;
        }
        if self.cyclic_x {
            if self.nx == 1 {
                return Some((0, 0, 0.0));
            }
            let n = self.nx as f64;
            let mut wrapped = xi.rem_euclid(n);
            if wrapped >= n {
                wrapped = 0.0;
            }
            let ix = (wrapped.floor() as usize).min(self.nx - 1);
            let ix_next = if ix + 1 == self.nx { 0 } else { ix + 1 };
            let sx = wrapped - ix as f64;
            Some((ix, ix_next, sx))
        } else {
            if !(0.0 <= xi && xi <= self.max_x_index) {
                return None;
            }
            if self.nx == 1 {
                return Some((0, 0, 0.0));
            }
            if clamp_last_node {
                let ix = xi as usize;
                let ix_next = if ix >= self.nx - 1 { ix } else { ix + 1 };
                let sx = xi - ix as f64;
                Some((ix, ix_next, sx))
            } else {
                let ix = xi.max(0.0).min(self.max_cell_x).floor() as usize;
                Some((ix, ix + 1, xi - ix as f64))
            }
        }
    }

    #[inline]
    pub(super) fn contains_data(&self, x: f64, y: f64) -> bool {
        let yi = (y - self.y_origin) * self.inv_dy;
        if !(0.0 <= yi && yi <= self.max_y_index) {
            return false;
        }
        if self.cyclic_x {
            x.is_finite()
        } else {
            let xi = (x - self.x_origin) * self.inv_dx;
            0.0 <= xi && xi <= self.max_x_index
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct SampleState {
    pub(super) display_x: f64,
    pub(super) display_y: f64,
    pub(super) j00: f64,
    pub(super) j01: f64,
    pub(super) j10: f64,
    pub(super) j11: f64,
    pub(super) dir_x: f64,
    pub(super) dir_y: f64,
    pub(super) speed_sq: f64,
}

#[inline]
pub(super) fn sample_state(
    grid: &GridInfo,
    u_data: &[f64],
    v_data: &[f64],
    display_data: &[f64],
    cell_valid: &[bool],
    x: f64,
    y: f64,
) -> Option<SampleState> {
    if grid.nx < 2 || grid.ny < 2 {
        return None;
    }
    if grid.geographic_cos_lat && (!y.is_finite() || y.abs() >= grid.polar_lat_limit_deg) {
        return None;
    }

    let (ix, ix_next, sx) = grid.resolve_cell_x(x, false)?;
    let yi = (y - grid.y_origin) * grid.inv_dy;
    if !(0.0 <= yi && yi <= grid.max_y_index) {
        return None;
    }

    let iy = yi.max(0.0).min(grid.max_cell_y).floor() as usize;
    if !cell_valid[iy * grid.cell_nx() + ix] {
        return None;
    }

    let sy = yi - iy as f64;
    let one_minus_sx = 1.0 - sx;
    let one_minus_sy = 1.0 - sy;
    let nx = grid.nx;

    let row0 = iy * nx;
    let row1 = row0 + nx;
    let idx00 = row0 + ix;
    let idx01 = row0 + ix_next;
    let idx10 = row1 + ix;
    let idx11 = row1 + ix_next;

    let u00 = u_data[idx00];
    let u01 = u_data[idx01];
    let u10 = u_data[idx10];
    let u11 = u_data[idx11];
    let v00 = v_data[idx00];
    let v01 = v_data[idx01];
    let v10 = v_data[idx10];
    let v11 = v_data[idx11];

    let u_value =
        (u00 * one_minus_sx + u01 * sx) * one_minus_sy + (u10 * one_minus_sx + u11 * sx) * sy;
    let v_value =
        (v00 * one_minus_sx + v01 * sx) * one_minus_sy + (v10 * one_minus_sx + v11 * sx) * sy;
    if !u_value.is_finite() || !v_value.is_finite() {
        return None;
    }
    let speed_sq = u_value * u_value + v_value * v_value;
    if !speed_sq.is_finite() || speed_sq <= 0.0 {
        return None;
    }

    let u_eff = if grid.geographic_cos_lat {
        let cos_lat = y.to_radians().cos();
        if !cos_lat.is_finite() || cos_lat.abs() <= COS_LAT_POLE_EPS {
            return None;
        }
        let scaled = u_value / cos_lat;
        if !scaled.is_finite() {
            return None;
        }
        scaled
    } else {
        u_value
    };

    let d00 = idx00 * 2;
    let d01 = idx01 * 2;
    let d10 = idx10 * 2;
    let d11 = idx11 * 2;

    let p00x = display_data[d00];
    let p00y = display_data[d00 + 1];
    let p01x = display_data[d01];
    let p01y = display_data[d01 + 1];
    let p10x = display_data[d10];
    let p10y = display_data[d10 + 1];
    let p11x = display_data[d11];
    let p11y = display_data[d11 + 1];

    let display_x =
        (p00x * one_minus_sx + p01x * sx) * one_minus_sy + (p10x * one_minus_sx + p11x * sx) * sy;
    let display_y =
        (p00y * one_minus_sx + p01y * sx) * one_minus_sy + (p10y * one_minus_sx + p11y * sx) * sy;
    let j00 = ((p01x - p00x) * one_minus_sy + (p11x - p10x) * sy) * grid.inv_dx;
    let j10 = ((p01y - p00y) * one_minus_sy + (p11y - p10y) * sy) * grid.inv_dx;
    let j01 = ((p10x - p00x) * one_minus_sx + (p11x - p01x) * sx) * grid.inv_dy;
    let j11 = ((p10y - p00y) * one_minus_sx + (p11y - p01y) * sx) * grid.inv_dy;

    if !display_x.is_finite() || !display_y.is_finite() {
        return None;
    }
    jacobian_det_is_valid(j00, j01, j10, j11)?;

    let vec_x = j00 * u_eff + j01 * v_value;
    let vec_y = j10 * u_eff + j11 * v_value;
    let vec_norm = fast_hypot(vec_x, vec_y);
    let term_scale = (fast_hypot(j00, j10) * u_eff.abs()).max(fast_hypot(j01, j11) * v_value.abs());
    if !vec_norm.is_finite()
        || !term_scale.is_finite()
        || term_scale <= 0.0
        || vec_norm <= RELATIVE_TANGENT_NORM_EPS * term_scale
    {
        return None;
    }

    let inv_vec_norm = 1.0 / vec_norm;
    Some(SampleState {
        display_x,
        display_y,
        j00,
        j01,
        j10,
        j11,
        dir_x: vec_x * inv_vec_norm,
        dir_y: vec_y * inv_vec_norm,
        speed_sq,
    })
}

#[inline]
fn sample_scalar_field(grid: &GridInfo, field_data: &[f64], x: f64, y: f64) -> Option<f64> {
    if grid.nx < 1 || grid.ny < 1 {
        return None;
    }

    let (ix, ix_next, sx) = grid.resolve_cell_x(x, true)?;
    let yi = (y - grid.y_origin) * grid.inv_dy;
    if !(0.0 <= yi && yi <= grid.max_y_index) {
        return None;
    }

    let iy = yi as usize;
    let iy_next = if iy == grid.ny - 1 { iy } else { iy + 1 };

    let sy = yi - iy as f64;

    let a00 = field_data[iy * grid.nx + ix];
    let a01 = field_data[iy * grid.nx + ix_next];
    let a10 = field_data[iy_next * grid.nx + ix];
    let a11 = field_data[iy_next * grid.nx + ix_next];

    let value = (a00 * (1.0 - sx) + a01 * sx) * (1.0 - sy) + (a10 * (1.0 - sx) + a11 * sx) * sy;
    if value.is_finite() {
        Some(value)
    } else {
        None
    }
}

/// Bilinearly sample one scalar value from a 2D regular grid `(ny, nx)`.
#[expect(
    clippy::too_many_arguments,
    reason = "public grid sampling API exposes flat field, coordinate, and periodicity parameters for FFI callers"
)]
pub fn sample_grid_field(
    field: &[f64],
    ny: usize,
    nx: usize,
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    x: f64,
    y: f64,
    cyclic_x: bool,
) -> Result<Option<f64>, NclCurlyError> {
    let expected = ny
        .checked_mul(nx)
        .ok_or_else(|| NclCurlyError::new("field dimensions overflow"))?;
    if field.len() != expected {
        return Err(NclCurlyError::new("field shape does not match (ny, nx)"));
    }
    let Some(grid) = GridInfo::new(ny, nx, x_origin, y_origin, dx, dy, cyclic_x) else {
        return Ok(None);
    };
    Ok(sample_scalar_field(&grid, field, x, y))
}

/// Bilinearly sample a 2D scalar field `(ny, nx)` at a flat `(N, 2)` array of coordinates.
///
/// Out-of-bounds or non-finite samples yield `f64::NAN`.
#[expect(
    clippy::too_many_arguments,
    reason = "public batch grid sampling API exposes flat field, coordinate, and point-array parameters for FFI callers"
)]
pub fn sample_grid_field_array(
    field: &[f64],
    ny: usize,
    nx: usize,
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    points: &[f64],
    cyclic_x: bool,
) -> Result<Vec<f64>, NclCurlyError> {
    let expected = ny
        .checked_mul(nx)
        .ok_or_else(|| NclCurlyError::new("field dimensions overflow"))?;
    if field.len() != expected {
        return Err(NclCurlyError::new("field shape does not match (ny, nx)"));
    }
    if points.len() % 2 != 0 {
        return Err(NclCurlyError::new("points must have shape (N, 2) or (2,)"));
    }

    let point_count = points.len() / 2;
    let mut output = vec![f64::NAN; point_count];
    if point_count == 0 {
        return Ok(output);
    }

    let Some(grid) = GridInfo::new(ny, nx, x_origin, y_origin, dx, dy, cyclic_x) else {
        return Ok(output);
    };
    if point_count >= PARALLEL_SAMPLE_THRESHOLD {
        for_each_chunks_mut(&mut output, 512, &|chunk_idx, out_chunk| {
            let start = chunk_idx * 512;
            for (offset, out_val) in out_chunk.iter_mut().enumerate() {
                let idx = start + offset;
                if let Some(value) =
                    sample_scalar_field(&grid, field, points[idx * 2], points[idx * 2 + 1])
                {
                    *out_val = value;
                }
            }
        });
    } else {
        for (idx, out_val) in output.iter_mut().enumerate() {
            if let Some(value) =
                sample_scalar_field(&grid, field, points[idx * 2], points[idx * 2 + 1])
            {
                *out_val = value;
            }
        }
    }

    Ok(output)
}

#[inline]
pub(crate) fn lower_half_median_limit_sq(
    edges_sq: &mut [f64],
    seam_ratio_limit: f64,
    min_limit: f64,
) -> Option<f64> {
    if edges_sq.is_empty() {
        return None;
    }
    let lower_count = (edges_sq.len() / 2).max(1);
    let mid = lower_count / 2;
    edges_sq.select_nth_unstable_by(mid, f64::total_cmp);
    let median = if lower_count % 2 == 1 {
        edges_sq[mid].sqrt()
    } else {
        let left_max = edges_sq[..mid].iter().copied().fold(0.0_f64, f64::max);
        0.5 * (left_max.sqrt() + edges_sq[mid].sqrt())
    };
    let limit = (median * seam_ratio_limit).max(min_limit);
    if limit.is_finite() && limit > 0.0 {
        Some(limit * limit)
    } else {
        None
    }
}

#[inline]
pub(crate) fn edge_dot_nonpositive(dx: f64, dy: f64, adx: f64, ady: f64) -> bool {
    let dot = dx * adx + dy * ady;
    if dot.is_finite() {
        return dot <= 0.0;
    }
    // Overflow-safe fallback for huge coordinates.
    let s1 = dx.abs().max(dy.abs());
    let s2 = adx.abs().max(ady.abs());
    if s1 == 0.0 || s2 == 0.0 {
        return true;
    }
    (dx / s1) * (adx / s2) + (dy / s1) * (ady / s2) <= 0.0
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "seam-edge statistics helper takes unpacked neighbor coordinates and running accumulators in a grid scan"
)]
fn update_adj_edge_stats(
    display_grid: &[f64],
    i0_node: usize,
    i1_node: usize,
    dx: f64,
    dy: f64,
    has_adj: &mut bool,
    reversed: &mut bool,
    max_adj_sq: &mut f64,
) {
    let i0 = i0_node * 2;
    let i1 = i1_node * 2;
    let adx = display_grid[i1] - display_grid[i0];
    let ady = display_grid[i1 + 1] - display_grid[i0 + 1];
    if adx.is_finite() && ady.is_finite() {
        let adj_sq = adx * adx + ady * ady;
        if adj_sq > 1e-18 {
            *has_adj = true;
            if edge_dot_nonpositive(dx, dy, adx, ady) {
                *reversed = true;
            }
            if adj_sq > *max_adj_sq {
                *max_adj_sq = adj_sq;
            }
        }
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "seam-edge classification takes unpacked edge lengths, neighbor stats, and threshold parameters"
)]
pub(crate) fn finalize_seam_edge(
    dx: f64,
    dy: f64,
    metric_sq: f64,
    inv_span_x: f64,
    inv_span_y: f64,
    has_adj: bool,
    reversed: bool,
    max_adj_sq: f64,
    seam_ratio_limit_sq: f64,
    seam_viewport_frac_sq: f64,
    reject_without_adj: bool,
) -> bool {
    if reversed {
        return true;
    }

    let fx = dx * inv_span_x;
    let fy = dy * inv_span_y;
    let vp_frac_sq = fx * fx + fy * fy;
    let exceeds_vp = !vp_frac_sq.is_finite() || vp_frac_sq > seam_viewport_frac_sq;
    if !exceeds_vp {
        return false;
    }
    if has_adj {
        !metric_sq.is_finite() || metric_sq > seam_ratio_limit_sq * max_adj_sq
    } else {
        reject_without_adj || !metric_sq.is_finite()
    }
}

#[cold]
#[expect(
    clippy::too_many_arguments,
    reason = "horizontal seam-edge detector takes unpacked grid slices, cell indices, and viewport thresholds"
)]
fn is_horizontal_seam_edge(
    display_grid: &[f64],
    nx: usize,
    iy: usize,
    ix: usize,
    dx: f64,
    dy: f64,
    len_sq: f64,
    inv_span_x: f64,
    inv_span_y: f64,
    cyclic_x: bool,
) -> bool {
    if !dx.is_finite() || !dy.is_finite() {
        return true;
    }
    let row_base = iy * nx;
    let mut has_adj = false;
    let mut reversed = false;
    let mut max_adj_sq = 0.0_f64;

    if (cyclic_x && nx > 2) || ix > 0 {
        let prev_ix = if ix > 0 { ix - 1 } else { nx - 1 };
        update_adj_edge_stats(
            display_grid,
            row_base + prev_ix,
            row_base + ix,
            dx,
            dy,
            &mut has_adj,
            &mut reversed,
            &mut max_adj_sq,
        );
    }
    if (cyclic_x && nx > 2) || ix + 1 < nx - 1 {
        let next_ix = if ix + 1 < nx { ix + 1 } else { 0 };
        let next_ix2 = if next_ix + 1 < nx { next_ix + 1 } else { 0 };
        update_adj_edge_stats(
            display_grid,
            row_base + next_ix,
            row_base + next_ix2,
            dx,
            dy,
            &mut has_adj,
            &mut reversed,
            &mut max_adj_sq,
        );
    }

    finalize_seam_edge(
        dx,
        dy,
        len_sq,
        inv_span_x,
        inv_span_y,
        has_adj,
        reversed,
        max_adj_sq,
        SEAM_RATIO_LIMIT_SQ,
        SEAM_VIEWPORT_FRAC_SQ,
        true,
    )
}

#[cold]
#[expect(
    clippy::too_many_arguments,
    reason = "vertical seam-edge detector takes unpacked grid slices, cell indices, and viewport thresholds"
)]
fn is_vertical_seam_edge(
    display_grid: &[f64],
    ny: usize,
    nx: usize,
    iy: usize,
    ix: usize,
    dx: f64,
    dy: f64,
    len_sq: f64,
    inv_span_x: f64,
    inv_span_y: f64,
) -> bool {
    if !dx.is_finite() || !dy.is_finite() {
        return true;
    }
    let mut has_adj = false;
    let mut reversed = false;
    let mut max_adj_sq = 0.0_f64;

    if iy > 0 {
        update_adj_edge_stats(
            display_grid,
            (iy - 1) * nx + ix,
            iy * nx + ix,
            dx,
            dy,
            &mut has_adj,
            &mut reversed,
            &mut max_adj_sq,
        );
    }
    if iy + 1 < ny - 1 {
        update_adj_edge_stats(
            display_grid,
            (iy + 1) * nx + ix,
            (iy + 2) * nx + ix,
            dx,
            dy,
            &mut has_adj,
            &mut reversed,
            &mut max_adj_sq,
        );
    }

    finalize_seam_edge(
        dx,
        dy,
        len_sq,
        inv_span_x,
        inv_span_y,
        has_adj,
        reversed,
        max_adj_sq,
        SEAM_RATIO_LIMIT_SQ,
        SEAM_VIEWPORT_FRAC_SQ,
        true,
    )
}

pub(crate) struct EdgeChunkStats {
    pub(crate) h_sq: Vec<f64>,
    pub(crate) v_sq: Vec<f64>,
    pub(crate) min_x: f64,
    pub(crate) max_x: f64,
    pub(crate) min_y: f64,
    pub(crate) max_y: f64,
}

#[derive(Clone, Copy)]
pub(crate) struct SeamBaselines {
    pub(crate) h_lim_sq: f64,
    pub(crate) v_lim_sq: f64,
    pub(crate) inv_span_x: f64,
    pub(crate) inv_span_y: f64,
}

/// Reduce display-edge chunk statistics into inverse viewport spans and horizontal/vertical
/// lower-half median seam baselines.
pub(crate) fn compute_seam_baselines<F>(
    ny: usize,
    use_parallel: bool,
    seam_ratio_limit: f64,
    min_limit: f64,
    collect_chunk: F,
) -> SeamBaselines
where
    F: Fn(usize, usize) -> EdgeChunkStats + Sync,
{
    let (h_limit_sq, v_limit_sq, min_x, max_x, min_y, max_y) = if use_parallel {
        const ROW_CHUNK: usize = 16;
        let n_chunks = ny.div_ceil(ROW_CHUNK);
        let chunk_stats: Vec<EdgeChunkStats> = map_tasks(n_chunks, &|chunk_idx| {
            let y_start = chunk_idx * ROW_CHUNK;
            let y_end = (y_start + ROW_CHUNK).min(ny);
            collect_chunk(y_start, y_end)
        });

        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for c in &chunk_stats {
            if c.min_x < min_x {
                min_x = c.min_x;
            }
            if c.max_x > max_x {
                max_x = c.max_x;
            }
            if c.min_y < min_y {
                min_y = c.min_y;
            }
            if c.max_y > max_y {
                max_y = c.max_y;
            }
        }

        let lims = map_tasks(2, &|idx| {
            if idx == 0 {
                let total_h: usize = chunk_stats.iter().map(|c| c.h_sq.len()).sum();
                let mut all_h = Vec::with_capacity(total_h);
                for c in &chunk_stats {
                    all_h.extend_from_slice(&c.h_sq);
                }
                lower_half_median_limit_sq(&mut all_h, seam_ratio_limit, min_limit)
            } else {
                let total_v: usize = chunk_stats.iter().map(|c| c.v_sq.len()).sum();
                let mut all_v = Vec::with_capacity(total_v);
                for c in &chunk_stats {
                    all_v.extend_from_slice(&c.v_sq);
                }
                lower_half_median_limit_sq(&mut all_v, seam_ratio_limit, min_limit)
            }
        });
        let h_lim = lims.first().copied().flatten();
        let v_lim = lims.get(1).copied().flatten();
        (h_lim, v_lim, min_x, max_x, min_y, max_y)
    } else {
        let mut stats = collect_chunk(0, ny);
        let h_lim = lower_half_median_limit_sq(&mut stats.h_sq, seam_ratio_limit, min_limit);
        let v_lim = lower_half_median_limit_sq(&mut stats.v_sq, seam_ratio_limit, min_limit);
        (
            h_lim,
            v_lim,
            stats.min_x,
            stats.max_x,
            stats.min_y,
            stats.max_y,
        )
    };

    let span_x = max_x - min_x;
    let span_y = max_y - min_y;
    let inv_span_x = if span_x.is_finite() && span_x > 1e-9 {
        1.0 / span_x
    } else {
        0.0
    };
    let inv_span_y = if span_y.is_finite() && span_y > 1e-9 {
        1.0 / span_y
    } else {
        0.0
    };
    SeamBaselines {
        h_lim_sq: h_limit_sq.unwrap_or(f64::INFINITY),
        v_lim_sq: v_limit_sq.unwrap_or(f64::INFINITY),
        inv_span_x,
        inv_span_y,
    }
}

fn collect_edge_chunk(
    display_grid: &[f64],
    ny: usize,
    nx: usize,
    y_start: usize,
    y_end: usize,
    cyclic_x: bool,
) -> EdgeChunkStats {
    let rows = y_end - y_start;
    let v_rows = y_end.min(ny - 1).saturating_sub(y_start);
    let h_per_row = if cyclic_x { nx } else { nx - 1 };
    let mut h_sq = Vec::with_capacity(rows * h_per_row);
    let mut v_sq = Vec::with_capacity(v_rows * nx);
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for iy in y_start..y_end {
        let row_offset = iy * nx * 2;
        let row = &display_grid[row_offset..row_offset + nx * 2];
        let first_x = row[0];
        let first_y = row[1];
        let first_fin = first_x.is_finite() && first_y.is_finite();
        let mut prev_x = first_x;
        let mut prev_y = first_y;
        let mut prev_fin = first_fin;
        if prev_fin {
            if prev_x < min_x {
                min_x = prev_x;
            }
            if prev_x > max_x {
                max_x = prev_x;
            }
            if prev_y < min_y {
                min_y = prev_y;
            }
            if prev_y > max_y {
                max_y = prev_y;
            }
        }
        for ix in 1..nx {
            let cx = row[ix * 2];
            let cy = row[ix * 2 + 1];
            let cur_fin = cx.is_finite() && cy.is_finite();
            if cur_fin {
                if cx < min_x {
                    min_x = cx;
                }
                if cx > max_x {
                    max_x = cx;
                }
                if cy < min_y {
                    min_y = cy;
                }
                if cy > max_y {
                    max_y = cy;
                }
                if prev_fin {
                    let dx = cx - prev_x;
                    let dy = cy - prev_y;
                    let sq = dx * dx + dy * dy;
                    if sq.is_finite() && sq > 1e-18 {
                        h_sq.push(sq);
                    }
                }
            }
            prev_x = cx;
            prev_y = cy;
            prev_fin = cur_fin;
        }
        if cyclic_x && prev_fin && first_fin {
            let dx = first_x - prev_x;
            let dy = first_y - prev_y;
            let sq = dx * dx + dy * dy;
            if sq.is_finite() && sq > 1e-18 {
                h_sq.push(sq);
            }
        }

        if iy + 1 < ny {
            let next_offset = (iy + 1) * nx * 2;
            let next_row = &display_grid[next_offset..next_offset + nx * 2];
            for ix in 0..nx {
                let p0x = row[ix * 2];
                let p0y = row[ix * 2 + 1];
                let p1x = next_row[ix * 2];
                let p1y = next_row[ix * 2 + 1];
                let dx = p1x - p0x;
                let dy = p1y - p0y;
                let sq = dx * dx + dy * dy;
                if sq.is_finite() && sq > 1e-18 {
                    v_sq.push(sq);
                }
            }
        }
    }

    EdgeChunkStats {
        h_sq,
        v_sq,
        min_x,
        max_x,
        min_y,
        max_y,
    }
}

/// Compute per-cell validity mask `(ny - 1, cell_nx)` for a mapped display grid `(ny, nx, 2)`.
///
/// When `cyclic_x` is `false`, `cell_nx = nx - 1`; when `cyclic_x` is `true`, `cell_nx = nx`
/// (including the wrap cell connecting column `nx - 1` back to column `0`).
/// A cell is valid when all four corner coordinates are finite and none of its horizontal
/// or vertical edges constitutes a projection seam jump. Horizontal and vertical edge
/// baselines are computed separately so anisotropic grids and log-pressure vertical
/// profiles are preserved while antimeridian/projection discontinuities are rejected.
pub fn compute_display_cell_valid(
    display_grid: &[f64],
    ny: usize,
    nx: usize,
    cyclic_x: bool,
) -> Result<Vec<bool>, NclCurlyError> {
    if ny < 2 || nx < 2 {
        return Err(NclCurlyError::new(
            "display_grid must contain at least one cell",
        ));
    }
    let expected = ny
        .checked_mul(nx)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| NclCurlyError::new("display_grid dimensions overflow"))?;
    if display_grid.len() != expected {
        return Err(NclCurlyError::new(
            "display_grid must have shape (ny, nx, 2)",
        ));
    }

    let cell_nx = if cyclic_x { nx } else { nx - 1 };
    let cell_ny = ny - 1;
    let total_cells = cell_ny * cell_nx;
    let use_parallel = total_cells >= PARALLEL_CELL_VALID_THRESHOLD;

    let SeamBaselines {
        h_lim_sq,
        v_lim_sq,
        inv_span_x,
        inv_span_y,
    } = compute_seam_baselines(
        ny,
        use_parallel,
        SEAM_RATIO_LIMIT,
        1e-6,
        |y_start, y_end| collect_edge_chunk(display_grid, ny, nx, y_start, y_end, cyclic_x),
    );

    let mut cell_valid = vec![false; total_cells];

    let eval_row = |iy: usize, row_out: &mut [bool]| {
        let top_row = &display_grid[iy * nx * 2..(iy + 1) * nx * 2];
        let bot_row = &display_grid[(iy + 1) * nx * 2..(iy + 2) * nx * 2];

        let mut p00x = top_row[0];
        let mut p00y = top_row[1];
        let mut p10x = bot_row[0];
        let mut p10y = bot_row[1];
        let mut left_fin =
            p00x.is_finite() && p00y.is_finite() && p10x.is_finite() && p10y.is_finite();

        for (ix, out_flag) in row_out.iter_mut().enumerate() {
            let ix_next = if cyclic_x && ix + 1 == nx { 0 } else { ix + 1 };
            let p01x = top_row[ix_next * 2];
            let p01y = top_row[ix_next * 2 + 1];
            let p11x = bot_row[ix_next * 2];
            let p11y = bot_row[ix_next * 2 + 1];
            let right_fin =
                p01x.is_finite() && p01y.is_finite() && p11x.is_finite() && p11y.is_finite();

            if left_fin && right_fin {
                let top_dx = p01x - p00x;
                let top_dy = p01y - p00y;
                let bot_dx = p11x - p10x;
                let bot_dy = p11y - p10y;
                let left_dx = p10x - p00x;
                let left_dy = p10y - p00y;
                let right_dx = p11x - p01x;
                let right_dy = p11y - p01y;

                let top_sq = top_dx * top_dx + top_dy * top_dy;
                let bot_sq = bot_dx * bot_dx + bot_dy * bot_dy;
                let left_sq = left_dx * left_dx + left_dy * left_dy;
                let right_sq = right_dx * right_dx + right_dy * right_dy;

                if top_sq.is_finite()
                    && bot_sq.is_finite()
                    && left_sq.is_finite()
                    && right_sq.is_finite()
                    && top_sq <= h_lim_sq
                    && bot_sq <= h_lim_sq
                    && left_sq <= v_lim_sq
                    && right_sq <= v_lim_sq
                {
                    *out_flag = true;
                } else {
                    let seam = ((!top_sq.is_finite() || top_sq > h_lim_sq)
                        && is_horizontal_seam_edge(
                            display_grid,
                            nx,
                            iy,
                            ix,
                            top_dx,
                            top_dy,
                            top_sq,
                            inv_span_x,
                            inv_span_y,
                            cyclic_x,
                        ))
                        || ((!bot_sq.is_finite() || bot_sq > h_lim_sq)
                            && is_horizontal_seam_edge(
                                display_grid,
                                nx,
                                iy + 1,
                                ix,
                                bot_dx,
                                bot_dy,
                                bot_sq,
                                inv_span_x,
                                inv_span_y,
                                cyclic_x,
                            ))
                        || ((!left_sq.is_finite() || left_sq > v_lim_sq)
                            && is_vertical_seam_edge(
                                display_grid,
                                ny,
                                nx,
                                iy,
                                ix,
                                left_dx,
                                left_dy,
                                left_sq,
                                inv_span_x,
                                inv_span_y,
                            ))
                        || ((!right_sq.is_finite() || right_sq > v_lim_sq)
                            && is_vertical_seam_edge(
                                display_grid,
                                ny,
                                nx,
                                iy,
                                ix_next,
                                right_dx,
                                right_dy,
                                right_sq,
                                inv_span_x,
                                inv_span_y,
                            ));
                    *out_flag = !seam;
                }
            }

            p00x = p01x;
            p00y = p01y;
            p10x = p11x;
            p10y = p11y;
            left_fin = right_fin;
        }
    };

    if use_parallel {
        for_each_chunks_mut(&mut cell_valid, cell_nx, &|iy, row_out| {
            eval_row(iy, row_out);
        });
    } else {
        for (iy, row_out) in cell_valid.chunks_mut(cell_nx).enumerate() {
            eval_row(iy, row_out);
        }
    }

    Ok(cell_valid)
}

#[inline]
fn sample_display_point(
    grid: &GridInfo,
    display: &[f64],
    cell_valid: &[bool],
    point_x: f64,
    point_y: f64,
    include_jacobian: bool,
) -> Option<(f64, f64, [f64; 4])> {
    let (ix, ix_next, sx) = grid.resolve_cell_x(point_x, false)?;
    let yi = (point_y - grid.y_origin) * grid.inv_dy;
    if !(0.0 <= yi && yi <= grid.max_y_index) {
        return None;
    }

    let iy = yi.max(0.0).min(grid.max_cell_y).floor() as usize;
    if !cell_valid[iy * grid.cell_nx() + ix] {
        return None;
    }

    let sy = yi - iy as f64;
    let one_minus_sx = 1.0 - sx;
    let one_minus_sy = 1.0 - sy;
    let row0 = iy * grid.nx;
    let row1 = row0 + grid.nx;
    let idx00 = (row0 + ix) * 2;
    let idx01 = (row0 + ix_next) * 2;
    let idx10 = (row1 + ix) * 2;
    let idx11 = (row1 + ix_next) * 2;

    let p00x = display[idx00];
    let p00y = display[idx00 + 1];
    let p01x = display[idx01];
    let p01y = display[idx01 + 1];
    let p10x = display[idx10];
    let p10y = display[idx10 + 1];
    let p11x = display[idx11];
    let p11y = display[idx11 + 1];

    let display_x =
        (p00x * one_minus_sx + p01x * sx) * one_minus_sy + (p10x * one_minus_sx + p11x * sx) * sy;
    let display_y =
        (p00y * one_minus_sx + p01y * sx) * one_minus_sy + (p10y * one_minus_sx + p11y * sx) * sy;
    if !display_x.is_finite() || !display_y.is_finite() {
        return None;
    }

    if !include_jacobian {
        return Some((display_x, display_y, [0.0; 4]));
    }

    let dfdx_x = ((p01x - p00x) * one_minus_sy + (p11x - p10x) * sy) * grid.inv_dx;
    let dfdx_y = ((p01y - p00y) * one_minus_sy + (p11y - p10y) * sy) * grid.inv_dx;
    let dfdy_x = ((p10x - p00x) * one_minus_sx + (p11x - p01x) * sx) * grid.inv_dy;
    let dfdy_y = ((p10y - p00y) * one_minus_sx + (p11y - p01y) * sx) * grid.inv_dy;

    if !dfdx_x.is_finite() || !dfdx_y.is_finite() || !dfdy_x.is_finite() || !dfdy_y.is_finite() {
        return None;
    }
    jacobian_det_is_valid(dfdx_x, dfdy_x, dfdx_y, dfdy_y)?;

    Some((display_x, display_y, [dfdx_x, dfdy_x, dfdx_y, dfdy_y]))
}

/// Bilinearly sample display-grid positions and optional local Jacobians for a batch of data-space points.
#[expect(
    clippy::too_many_arguments,
    reason = "public display-grid sampling API exposes flat grid, coordinate, and periodicity parameters for FFI callers"
)]
pub fn sample_display_grid(
    display_grid: &[f64],
    ny: usize,
    nx: usize,
    cell_valid: &[bool],
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    points: &[f64],
    include_jacobian: bool,
    cyclic_x: bool,
) -> Result<SampleDisplayGridResult, NclCurlyError> {
    if ny == 0 || nx == 0 {
        return Err(NclCurlyError::new("display_grid must have non-zero shape"));
    }
    let expected_display = ny
        .checked_mul(nx)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| NclCurlyError::new("display_grid dimensions overflow"))?;
    if display_grid.len() != expected_display {
        return Err(NclCurlyError::new(
            "display_grid must have shape (ny, nx, 2)",
        ));
    }
    let cell_nx = if cyclic_x { nx } else { nx - 1 };
    let expected_cells = (ny - 1)
        .checked_mul(cell_nx)
        .ok_or_else(|| NclCurlyError::new("cell_valid dimensions overflow"))?;
    if cell_valid.len() != expected_cells {
        return Err(NclCurlyError::new(if cyclic_x {
            "cell_valid must have shape (ny-1, nx)"
        } else {
            "cell_valid must have shape (ny-1, nx-1)"
        }));
    }
    if points.len() % 2 != 0 {
        return Err(NclCurlyError::new("points must have shape (N, 2) or (2,)"));
    }

    let point_count = points.len() / 2;
    let mut display_points = vec![f64::NAN; point_count * 2];
    let mut valid = vec![false; point_count];
    let mut jacobians = if include_jacobian {
        Some(vec![f64::NAN; point_count * 4])
    } else {
        None
    };

    if point_count == 0 || ny < 2 || nx < 2 {
        return Ok(SampleDisplayGridResult {
            display_points,
            jacobians,
            valid,
        });
    }

    let Some(grid) = GridInfo::new(ny, nx, x_origin, y_origin, dx, dy, cyclic_x) else {
        return Ok(SampleDisplayGridResult {
            display_points,
            jacobians,
            valid,
        });
    };

    if point_count >= PARALLEL_SAMPLE_THRESHOLD {
        if let Some(ref mut jacs) = jacobians {
            for_each_chunks_mut_3(
                &mut display_points,
                1024,
                &mut valid,
                512,
                jacs,
                2048,
                &|chunk_idx, dp_chunk, v_chunk, j_chunk| {
                    let start = chunk_idx * 512;
                    for i in 0..v_chunk.len() {
                        let idx = start + i;
                        if let Some((dx_val, dy_val, jac)) = sample_display_point(
                            &grid,
                            display_grid,
                            cell_valid,
                            points[idx * 2],
                            points[idx * 2 + 1],
                            true,
                        ) {
                            dp_chunk[i * 2] = dx_val;
                            dp_chunk[i * 2 + 1] = dy_val;
                            j_chunk[i * 4..i * 4 + 4].copy_from_slice(&jac);
                            v_chunk[i] = true;
                        }
                    }
                },
            );
        } else {
            for_each_chunks_mut_2(
                &mut display_points,
                1024,
                &mut valid,
                512,
                &|chunk_idx, dp_chunk, v_chunk| {
                    let start = chunk_idx * 512;
                    for i in 0..v_chunk.len() {
                        let idx = start + i;
                        if let Some((dx_val, dy_val, _)) = sample_display_point(
                            &grid,
                            display_grid,
                            cell_valid,
                            points[idx * 2],
                            points[idx * 2 + 1],
                            false,
                        ) {
                            dp_chunk[i * 2] = dx_val;
                            dp_chunk[i * 2 + 1] = dy_val;
                            v_chunk[i] = true;
                        }
                    }
                },
            );
        }
    } else {
        for idx in 0..point_count {
            if let Some((dx_val, dy_val, jac)) = sample_display_point(
                &grid,
                display_grid,
                cell_valid,
                points[idx * 2],
                points[idx * 2 + 1],
                include_jacobian,
            ) {
                display_points[idx * 2] = dx_val;
                display_points[idx * 2 + 1] = dy_val;
                if let Some(ref mut jacs) = jacobians {
                    jacs[idx * 4..idx * 4 + 4].copy_from_slice(&jac);
                }
                valid[idx] = true;
            }
        }
    }

    Ok(SampleDisplayGridResult {
        display_points,
        jacobians,
        valid,
    })
}
