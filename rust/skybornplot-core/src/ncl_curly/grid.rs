//! Regular-grid bilinear sampling, display-cell validity, and Jacobian evaluation.

use rayon::prelude::*;

use super::{NclCurlyError, SampleDisplayGridResult};

const PARALLEL_SAMPLE_THRESHOLD: usize = 2048;
const PARALLEL_CELL_VALID_THRESHOLD: usize = 4096;

#[derive(Clone, Copy)]
pub(super) struct GridInfo {
    pub(super) nx: usize,
    pub(super) ny: usize,
    x_origin: f64,
    y_origin: f64,
    dx_safe: f64,
    dy_safe: f64,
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
    ) -> Self {
        let dx_abs = dx.abs();
        let dy_abs = dy.abs();
        let dx_safe = if dx_abs > 1e-12 { dx_abs } else { 1e-12 };
        let dy_safe = if dy_abs > 1e-12 { dy_abs } else { 1e-12 };
        Self {
            nx,
            ny,
            x_origin,
            y_origin,
            dx_safe,
            dy_safe,
            inv_dx: 1.0 / dx_safe,
            inv_dy: 1.0 / dy_safe,
            max_x_index: nx.saturating_sub(1) as f64,
            max_y_index: ny.saturating_sub(1) as f64,
            max_cell_x: nx.saturating_sub(2) as f64,
            max_cell_y: ny.saturating_sub(2) as f64,
        }
    }

    #[inline]
    pub(super) fn contains_data(&self, x: f64, y: f64) -> bool {
        let xi = (x - self.x_origin) * self.inv_dx;
        let yi = (y - self.y_origin) * self.inv_dy;
        0.0 <= xi && xi <= self.max_x_index && 0.0 <= yi && yi <= self.max_y_index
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
    pub(super) speed: f64,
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

    let xi = (x - grid.x_origin) * grid.inv_dx;
    let yi = (y - grid.y_origin) * grid.inv_dy;
    if !(0.0 <= xi && xi <= grid.max_x_index && 0.0 <= yi && yi <= grid.max_y_index) {
        return None;
    }

    let ix = xi.max(0.0).min(grid.max_cell_x).floor() as usize;
    let iy = yi.max(0.0).min(grid.max_cell_y).floor() as usize;
    if !cell_valid[iy * (grid.nx - 1) + ix] {
        return None;
    }

    let sx = xi - ix as f64;
    let sy = yi - iy as f64;
    let one_minus_sx = 1.0 - sx;
    let one_minus_sy = 1.0 - sy;
    let nx = grid.nx;

    let idx00 = iy * nx + ix;
    let idx01 = iy * nx + (ix + 1);
    let idx10 = (iy + 1) * nx + ix;
    let idx11 = (iy + 1) * nx + (ix + 1);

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

    let display_x = p00x * one_minus_sx * one_minus_sy
        + p01x * sx * one_minus_sy
        + p10x * one_minus_sx * sy
        + p11x * sx * sy;
    let display_y = p00y * one_minus_sx * one_minus_sy
        + p01y * sx * one_minus_sy
        + p10y * one_minus_sx * sy
        + p11y * sx * sy;
    let j00 = ((p01x - p00x) * one_minus_sy + (p11x - p10x) * sy) / grid.dx_safe;
    let j10 = ((p01y - p00y) * one_minus_sy + (p11y - p10y) * sy) / grid.dx_safe;
    let j01 = ((p10x - p00x) * one_minus_sx + (p11x - p01x) * sx) / grid.dy_safe;
    let j11 = ((p10y - p00y) * one_minus_sx + (p11y - p01y) * sx) / grid.dy_safe;

    let det = j00 * j11 - j01 * j10;
    if !display_x.is_finite() || !display_y.is_finite() || !det.is_finite() || det.abs() <= 1e-12
    {
        return None;
    }

    let vec_x = j00 * u_value + j01 * v_value;
    let vec_y = j10 * u_value + j11 * v_value;
    let vec_norm = vec_x.hypot(vec_y);
    if !vec_norm.is_finite() || vec_norm <= 1e-12 {
        return None;
    }

    let speed = u_value.hypot(v_value);
    if !speed.is_finite() {
        return None;
    }

    Some(SampleState {
        display_x,
        display_y,
        j00,
        j01,
        j10,
        j11,
        dir_x: vec_x / vec_norm,
        dir_y: vec_y / vec_norm,
        speed,
    })
}

#[inline]
fn sample_scalar_field(grid: &GridInfo, field_data: &[f64], x: f64, y: f64) -> Option<f64> {
    if grid.nx < 1 || grid.ny < 1 {
        return None;
    }

    let xi = (x - grid.x_origin) * grid.inv_dx;
    let yi = (y - grid.y_origin) * grid.inv_dy;
    if !(0.0 <= xi && xi <= grid.max_x_index && 0.0 <= yi && yi <= grid.max_y_index) {
        return None;
    }

    let ix = xi as usize;
    let iy = yi as usize;
    let ix_next = if ix == grid.nx - 1 { ix } else { ix + 1 };
    let iy_next = if iy == grid.ny - 1 { iy } else { iy + 1 };

    let sx = xi - ix as f64;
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
#[allow(clippy::too_many_arguments)]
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
) -> Result<Option<f64>, NclCurlyError> {
    let expected = ny
        .checked_mul(nx)
        .ok_or_else(|| NclCurlyError::new("field dimensions overflow"))?;
    if field.len() != expected {
        return Err(NclCurlyError::new("field shape does not match (ny, nx)"));
    }
    let grid = GridInfo::new(ny, nx, x_origin, y_origin, dx, dy);
    Ok(sample_scalar_field(&grid, field, x, y))
}

/// Bilinearly sample a 2D scalar field `(ny, nx)` at a flat `(N, 2)` array of coordinates.
///
/// Out-of-bounds or non-finite samples yield `f64::NAN`.
#[allow(clippy::too_many_arguments)]
pub fn sample_grid_field_array(
    field: &[f64],
    ny: usize,
    nx: usize,
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    points: &[f64],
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

    let grid = GridInfo::new(ny, nx, x_origin, y_origin, dx, dy);
    if point_count >= PARALLEL_SAMPLE_THRESHOLD {
        output
            .par_chunks_mut(512)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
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

/// Compute per-cell validity mask `(ny - 1, nx - 1)` for a mapped display grid `(ny, nx, 2)`.
///
/// A cell is valid when all four corner coordinates are finite and none of its four
/// edge lengths exceeds the projection seam jump threshold (`12 * median(lower half)`).
pub fn compute_display_cell_valid(
    display_grid: &[f64],
    ny: usize,
    nx: usize,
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
        return Err(NclCurlyError::new("display_grid must have shape (ny, nx, 2)"));
    }

    let n_edges = ny * (nx - 1) + (ny - 1) * nx;
    let mut edges = Vec::with_capacity(n_edges);

    for iy in 0..ny {
        for ix in 0..(nx - 1) {
            let left_idx = (iy * nx + ix) * 2;
            let right_idx = (iy * nx + ix + 1) * 2;
            let length = (display_grid[right_idx] - display_grid[left_idx])
                .hypot(display_grid[right_idx + 1] - display_grid[left_idx + 1]);
            if length.is_finite() && length > 1e-9 {
                edges.push(length);
            }
        }
    }
    for iy in 0..(ny - 1) {
        for ix in 0..nx {
            let top_idx = (iy * nx + ix) * 2;
            let bottom_idx = ((iy + 1) * nx + ix) * 2;
            let length = (display_grid[bottom_idx] - display_grid[top_idx])
                .hypot(display_grid[bottom_idx + 1] - display_grid[top_idx + 1]);
            if length.is_finite() && length > 1e-9 {
                edges.push(length);
            }
        }
    }

    let jump_limit = if !edges.is_empty() {
        let lower_count = (edges.len() / 2).max(1);
        let mid = lower_count / 2;
        edges.select_nth_unstable_by(mid, f64::total_cmp);
        let median = if lower_count % 2 == 1 {
            edges[mid]
        } else {
            let left_max = edges[..mid]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            0.5 * (left_max + edges[mid])
        };
        Some((median * 12.0).max(1e-6))
    } else {
        None
    };

    let cell_nx = nx - 1;
    let cell_ny = ny - 1;
    let total_cells = cell_ny * cell_nx;
    let mut cell_valid = vec![false; total_cells];

    let eval_row = |iy: usize, row_out: &mut [bool]| {
        for (ix, out_flag) in row_out.iter_mut().enumerate() {
            let idx00 = (iy * nx + ix) * 2;
            let idx01 = (iy * nx + ix + 1) * 2;
            let idx10 = ((iy + 1) * nx + ix) * 2;
            let idx11 = ((iy + 1) * nx + ix + 1) * 2;

            let finite_cell = display_grid[idx00].is_finite()
                && display_grid[idx00 + 1].is_finite()
                && display_grid[idx01].is_finite()
                && display_grid[idx01 + 1].is_finite()
                && display_grid[idx10].is_finite()
                && display_grid[idx10 + 1].is_finite()
                && display_grid[idx11].is_finite()
                && display_grid[idx11 + 1].is_finite();

            if !finite_cell {
                *out_flag = false;
                continue;
            }
            let Some(limit) = jump_limit else {
                *out_flag = true;
                continue;
            };

            let top_edge = (display_grid[idx01] - display_grid[idx00])
                .hypot(display_grid[idx01 + 1] - display_grid[idx00 + 1]);
            let bottom_edge = (display_grid[idx11] - display_grid[idx10])
                .hypot(display_grid[idx11 + 1] - display_grid[idx10 + 1]);
            let left_edge = (display_grid[idx10] - display_grid[idx00])
                .hypot(display_grid[idx10 + 1] - display_grid[idx00 + 1]);
            let right_edge = (display_grid[idx11] - display_grid[idx01])
                .hypot(display_grid[idx11 + 1] - display_grid[idx01 + 1]);
            let max_edge = top_edge.max(bottom_edge).max(left_edge.max(right_edge));
            *out_flag = max_edge.is_finite() && max_edge <= limit;
        }
    };

    if total_cells >= PARALLEL_CELL_VALID_THRESHOLD {
        cell_valid
            .par_chunks_mut(cell_nx)
            .enumerate()
            .for_each(|(iy, row_out)| eval_row(iy, row_out));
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
    let xi = (point_x - grid.x_origin) * grid.inv_dx;
    let yi = (point_y - grid.y_origin) * grid.inv_dy;
    if !(0.0 <= xi && xi <= grid.max_x_index && 0.0 <= yi && yi <= grid.max_y_index) {
        return None;
    }

    let ix = xi.max(0.0).min(grid.max_cell_x).floor() as usize;
    let iy = yi.max(0.0).min(grid.max_cell_y).floor() as usize;
    if !cell_valid[iy * (grid.nx - 1) + ix] {
        return None;
    }

    let sx = xi - ix as f64;
    let sy = yi - iy as f64;
    let one_minus_sx = 1.0 - sx;
    let one_minus_sy = 1.0 - sy;
    let idx00 = (iy * grid.nx + ix) * 2;
    let idx01 = (iy * grid.nx + ix + 1) * 2;
    let idx10 = ((iy + 1) * grid.nx + ix) * 2;
    let idx11 = ((iy + 1) * grid.nx + ix + 1) * 2;

    let p00x = display[idx00];
    let p00y = display[idx00 + 1];
    let p01x = display[idx01];
    let p01y = display[idx01 + 1];
    let p10x = display[idx10];
    let p10y = display[idx10 + 1];
    let p11x = display[idx11];
    let p11y = display[idx11 + 1];

    let display_x = p00x * one_minus_sx * one_minus_sy
        + p01x * sx * one_minus_sy
        + p10x * one_minus_sx * sy
        + p11x * sx * sy;
    let display_y = p00y * one_minus_sx * one_minus_sy
        + p01y * sx * one_minus_sy
        + p10y * one_minus_sx * sy
        + p11y * sx * sy;
    if !display_x.is_finite() || !display_y.is_finite() {
        return None;
    }

    if !include_jacobian {
        return Some((display_x, display_y, [0.0; 4]));
    }

    let dfdx_x = ((p01x - p00x) * one_minus_sy + (p11x - p10x) * sy) / grid.dx_safe;
    let dfdx_y = ((p01y - p00y) * one_minus_sy + (p11y - p10y) * sy) / grid.dx_safe;
    let dfdy_x = ((p10x - p00x) * one_minus_sx + (p11x - p01x) * sx) / grid.dy_safe;
    let dfdy_y = ((p10y - p00y) * one_minus_sx + (p11y - p01y) * sx) / grid.dy_safe;
    let det = dfdx_x * dfdy_y - dfdy_x * dfdx_y;

    if !dfdx_x.is_finite()
        || !dfdx_y.is_finite()
        || !dfdy_x.is_finite()
        || !dfdy_y.is_finite()
        || !det.is_finite()
        || det.abs() <= 1e-12
    {
        return None;
    }

    Some((display_x, display_y, [dfdx_x, dfdy_x, dfdx_y, dfdy_y]))
}

/// Bilinearly sample display-grid positions and optional local Jacobians for a batch of data-space points.
#[allow(clippy::too_many_arguments)]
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
) -> Result<SampleDisplayGridResult, NclCurlyError> {
    if ny == 0 || nx == 0 {
        return Err(NclCurlyError::new("display_grid must have non-zero shape"));
    }
    let expected_display = ny
        .checked_mul(nx)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| NclCurlyError::new("display_grid dimensions overflow"))?;
    if display_grid.len() != expected_display {
        return Err(NclCurlyError::new("display_grid must have shape (ny, nx, 2)"));
    }
    let expected_cells = (ny - 1)
        .checked_mul(nx - 1)
        .ok_or_else(|| NclCurlyError::new("cell_valid dimensions overflow"))?;
    if cell_valid.len() != expected_cells {
        return Err(NclCurlyError::new(
            "cell_valid must have shape (ny-1, nx-1)",
        ));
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

    let grid = GridInfo::new(ny, nx, x_origin, y_origin, dx, dy);

    if point_count >= PARALLEL_SAMPLE_THRESHOLD {
        if let Some(ref mut jacs) = jacobians {
            display_points
                .par_chunks_mut(1024)
                .zip(valid.par_chunks_mut(512))
                .zip(jacs.par_chunks_mut(2048))
                .enumerate()
                .for_each(|(chunk_idx, ((dp_chunk, v_chunk), j_chunk))| {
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
                });
        } else {
            display_points
                .par_chunks_mut(1024)
                .zip(valid.par_chunks_mut(512))
                .enumerate()
                .for_each(|(chunk_idx, (dp_chunk, v_chunk))| {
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
                });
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
