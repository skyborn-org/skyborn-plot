//! Native irregular rectilinear grid transforms (`compc <-> data`, `compc <-> display`),
//! damped 2D Newton inverse stepping, and `<= 24`-step binary-search boundary clipping.

use rayon::prelude::*;

use crate::ncl_curly::grid::{
    compute_seam_baselines, edge_dot_nonpositive, finalize_seam_edge, EdgeChunkStats,
    SeamBaselines, PARALLEL_CELL_VALID_THRESHOLD,
};
use crate::ncl_curly::{clip_display_step_to_viewport, fast_hypot, viewport_contains};

use super::NclStreamError;

const PARALLEL_SAMPLE_THRESHOLD: usize = 2048;
const BOUNDARY_EPS: f64 = 1e-11;
const NEWTON_RESIDUAL_SQ_TIGHT: f64 = 1e-12;
const JACOBIAN_DET_EPS: f64 = 1e-18;

/// Validated thresholds controlling rectilinear projection-seam detection in
/// [`compute_rectilinear_display_cell_valid_with_config`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeamDetectionConfig {
    /// Maximum allowed ratio between a data-step-normalized edge length (`disp_len / data_step`)
    /// and its adjacent normalized edges before flagging a projection seam (`> 1.0`).
    pub seam_ratio_limit: f64,
    /// Minimum fraction of the display span (`(0, 1]`) an edge must traverse before
    /// ratio-based seam rejection triggers (edge reversals always trigger).
    pub seam_viewport_frac: f64,
}

impl Default for SeamDetectionConfig {
    fn default() -> Self {
        Self {
            seam_ratio_limit: 12.0,
            seam_viewport_frac: 0.15,
        }
    }
}

impl SeamDetectionConfig {
    /// Validate seam detection parameters.
    pub fn validate(&self) -> Result<(), NclStreamError> {
        if !self.seam_ratio_limit.is_finite() || self.seam_ratio_limit <= 1.0 {
            return Err(NclStreamError::new(
                "seam_ratio_limit must be finite and > 1.0",
            ));
        }
        if !self.seam_viewport_frac.is_finite()
            || self.seam_viewport_frac <= 0.0
            || self.seam_viewport_frac > 1.0
        {
            return Err(NclStreamError::new(
                "seam_viewport_frac must be finite and in (0, 1]",
            ));
        }
        Ok(())
    }
}

/// Periodic x-axis descriptor shared between grid mapping and rectilinear scalar sampling.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CyclicAxisSpec {
    pub(crate) cyclic_x: bool,
    pub(crate) period_x: f64,
    pub(crate) wrap_dx: f64,
    pub(crate) has_open_wrap_cell: bool,
    pub(crate) cx_period: f64,
}

impl CyclicAxisSpec {
    /// Validate periodicity against strictly increasing `x_coords` and compute wrap geometry.
    pub(crate) fn from_coords(
        x_coords: &[f64],
        cyclic_x: bool,
        period_x: f64,
    ) -> Result<Self, NclStreamError> {
        let nx = x_coords.len();
        if !cyclic_x {
            return Ok(Self {
                cyclic_x: false,
                period_x,
                wrap_dx: 0.0,
                has_open_wrap_cell: false,
                cx_period: (nx - 1) as f64,
            });
        }
        if !period_x.is_finite() || period_x <= 0.0 {
            return Err(NclStreamError::new(
                "period_x must be finite and positive when cyclic_x is true",
            ));
        }
        let x_span = x_coords[nx - 1] - x_coords[0];
        if x_span > period_x + 1e-6 * period_x {
            return Err(NclStreamError::new(
                "x_coords span exceeds period_x for cyclic_x=true",
            ));
        }
        let raw_wrap = (x_coords[0] + period_x) - x_coords[nx - 1];
        let has_open_wrap_cell = raw_wrap > 1e-9 * period_x;
        let cx_period = if has_open_wrap_cell {
            nx as f64
        } else {
            (nx - 1) as f64
        };
        Ok(Self {
            cyclic_x: true,
            period_x,
            wrap_dx: raw_wrap.max(0.0),
            has_open_wrap_cell,
            cx_period,
        })
    }

    /// Number of horizontal cells (`nx` for an open periodic wrap axis, `nx - 1` otherwise).
    #[inline]
    pub(crate) fn cell_nx(&self, nx: usize) -> usize {
        if self.cyclic_x && self.has_open_wrap_cell {
            nx
        } else {
            nx.saturating_sub(1)
        }
    }

    /// Map data `x` into continuous computational index `cx`.
    #[inline]
    pub(crate) fn data_to_compc(&self, x_coords: &[f64], x: f64) -> Option<f64> {
        if !x.is_finite() {
            return None;
        }
        if !self.cyclic_x {
            return data_1d_to_compc(x_coords, x);
        }
        let x0 = x_coords[0];
        let xw = wrap_periodic_x(x, x0, self.period_x);
        let nx = x_coords.len();
        let x_last = x_coords[nx - 1];
        if xw <= x_last {
            data_1d_to_compc(x_coords, xw)
        } else if self.has_open_wrap_cell {
            let frac = ((xw - x_last) / self.wrap_dx).clamp(0.0, 1.0);
            Some((nx - 1) as f64 + frac)
        } else {
            Some(0.0)
        }
    }

    /// Resolve data `x` into `(ix, ix_next, sx)` cell indices and normalized offset.
    #[inline]
    pub(crate) fn resolve_data_x(&self, x_coords: &[f64], x: f64) -> Option<(usize, usize, f64)> {
        let nx = x_coords.len();
        let cx = self.data_to_compc(x_coords, x)?;
        if self.cyclic_x && cx >= (nx - 1) as f64 && self.has_open_wrap_cell {
            return Some((nx - 1, 0, (cx - (nx - 1) as f64).clamp(0.0, 1.0)));
        }
        let ix = (cx.floor() as usize).min(nx - 2);
        Some((ix, ix + 1, cx - ix as f64))
    }
}

/// Return the expected horizontal cell count (`nx` for open periodic axes, `nx - 1` otherwise)
/// derived from `CyclicAxisSpec::from_coords`.
pub fn expected_cell_nx(x_coords: &[f64], cyclic_x: bool, period_x: f64) -> usize {
    let nx = x_coords.len();
    if nx < 2 || !cyclic_x {
        return nx.saturating_sub(1);
    }
    match CyclicAxisSpec::from_coords(x_coords, true, period_x) {
        Ok(spec) => spec.cell_nx(nx),
        Err(_) => nx - 1,
    }
}

/// Strictly increasing 1D rectilinear coordinate grid paired with a mapped `(ny, nx, 2)`
/// display-space coordinate mesh and `(ny - 1, cell_nx)` seam-validity mask.
#[derive(Clone, Copy)]
pub struct RectilinearDisplayGrid<'a> {
    pub(crate) x_coords: &'a [f64],
    pub(crate) y_coords: &'a [f64],
    pub(crate) display_grid: &'a [f64],
    pub(crate) cell_valid: &'a [bool],
    pub(crate) nx: usize,
    pub(crate) ny: usize,
    pub(crate) cell_nx: usize,
    pub(crate) cell_ny: usize,
    pub(crate) cyclic: CyclicAxisSpec,
}

/// Bilinear display coordinates and `compc`-space Jacobian at a computational point `(cx, cy)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DisplayEval {
    pub(crate) disp_x: f64,
    pub(crate) disp_y: f64,
    /// `d(disp_x)/d(cx)`
    pub(crate) j00_c: f64,
    /// `d(disp_x)/d(cy)`
    pub(crate) j01_c: f64,
    /// `d(disp_y)/d(cx)`
    pub(crate) j10_c: f64,
    /// `d(disp_y)/d(cy)`
    pub(crate) j11_c: f64,
    pub(crate) dx_cell: f64,
    pub(crate) dy_cell: f64,
}

/// Validate strictly increasing finite 1D coordinates of length `>= 2`.
pub(crate) fn validate_strictly_increasing(
    coords: &[f64],
    name: &str,
) -> Result<(), NclStreamError> {
    if coords.len() < 2 {
        return Err(NclStreamError::new(format!(
            "{name} must contain at least 2 coordinates"
        )));
    }
    for (idx, &val) in coords.iter().enumerate() {
        if !val.is_finite() {
            return Err(NclStreamError::new(format!(
                "{name} contains non-finite value at index {idx}"
            )));
        }
        if idx > 0 && val <= coords[idx - 1] {
            return Err(NclStreamError::new(format!(
                "{name} must be strictly increasing"
            )));
        }
    }
    Ok(())
}

/// Wrap a coordinate `x` into `[x0, x0 + period_x)` using Euclidean remainder.
#[inline]
pub(crate) fn wrap_periodic_x(x: f64, x0: f64, period_x: f64) -> f64 {
    let mut wrapped = x0 + (x - x0).rem_euclid(period_x);
    if wrapped >= x0 + period_x {
        wrapped = x0;
    }
    wrapped
}

/// Convert a strictly increasing 1D coordinate value to continuous computational index `c in [0, n-1]`.
#[inline]
pub(crate) fn data_1d_to_compc(coords: &[f64], val: f64) -> Option<f64> {
    let n = coords.len();
    if n < 2 || !val.is_finite() {
        return None;
    }
    let first = coords[0];
    let last = coords[n - 1];
    if val < first || val > last {
        return None;
    }
    if val == first {
        return Some(0.0);
    }
    if val == last {
        return Some((n - 1) as f64);
    }
    let pos = coords.partition_point(|&c| c <= val);
    let idx = pos.saturating_sub(1).min(n - 2);
    let span = coords[idx + 1] - coords[idx];
    let frac = (val - coords[idx]) / span;
    Some(idx as f64 + frac.clamp(0.0, 1.0))
}

impl<'a> RectilinearDisplayGrid<'a> {
    /// Construct and validate a rectilinear display grid wrapper.
    pub fn new(
        x_coords: &'a [f64],
        y_coords: &'a [f64],
        display_grid: &'a [f64],
        cell_valid: &'a [bool],
        cyclic_x: bool,
        period_x: f64,
    ) -> Result<Self, NclStreamError> {
        validate_strictly_increasing(x_coords, "x_coords")?;
        validate_strictly_increasing(y_coords, "y_coords")?;
        let nx = x_coords.len();
        let ny = y_coords.len();
        let expected_disp = ny
            .checked_mul(nx)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| NclStreamError::new("display_grid dimensions overflow"))?;
        if display_grid.len() != expected_disp {
            return Err(NclStreamError::new(
                "display_grid must have shape (ny, nx, 2)",
            ));
        }

        let cyclic = CyclicAxisSpec::from_coords(x_coords, cyclic_x, period_x)?;
        let cell_nx = cyclic.cell_nx(nx);
        let cell_ny = ny - 1;
        let expected_valid = cell_ny
            .checked_mul(cell_nx)
            .ok_or_else(|| NclStreamError::new("cell_valid dimensions overflow"))?;
        if cell_valid.len() != expected_valid {
            return Err(NclStreamError::new(
                if cyclic.cyclic_x && cyclic.has_open_wrap_cell {
                    "cell_valid must have shape (ny - 1, nx)"
                } else {
                    "cell_valid must have shape (ny - 1, nx - 1)"
                },
            ));
        }

        Ok(Self {
            x_coords,
            y_coords,
            display_grid,
            cell_valid,
            nx,
            ny,
            cell_nx,
            cell_ny,
            cyclic,
        })
    }

    /// Wrap computational x-coordinate when `cyclic_x` is enabled, or check `[0, nx - 1]` bounds.
    #[inline]
    pub(crate) fn normalize_cx(&self, cx: f64) -> Option<f64> {
        if !cx.is_finite() {
            return None;
        }
        if self.cyclic.cyclic_x {
            let mut w = cx.rem_euclid(self.cyclic.cx_period);
            if w >= self.cyclic.cx_period {
                w = 0.0;
            }
            Some(w)
        } else {
            let max_cx = (self.nx - 1) as f64;
            if cx < -BOUNDARY_EPS || cx > max_cx + BOUNDARY_EPS {
                None
            } else {
                Some(cx.clamp(0.0, max_cx))
            }
        }
    }

    /// Clamp computational y-coordinate within `[0, ny - 1]` within boundary tolerance.
    #[inline]
    pub(crate) fn normalize_cy(&self, cy: f64) -> Option<f64> {
        if !cy.is_finite() {
            return None;
        }
        let max_cy = (self.ny - 1) as f64;
        if cy < -BOUNDARY_EPS || cy > max_cy + BOUNDARY_EPS {
            None
        } else {
            Some(cy.clamp(0.0, max_cy))
        }
    }

    /// Resolve computational `(cx, cy)` to cell indices `(ix, ix_next, sx, iy, sy)`.
    #[inline]
    pub(crate) fn resolve_cell(&self, cx: f64, cy: f64) -> Option<(usize, usize, f64, usize, f64)> {
        let cx_norm = self.normalize_cx(cx)?;
        let cy_norm = self.normalize_cy(cy)?;

        let iy = (cy_norm.floor() as usize).min(self.ny - 2);
        let sy = cy_norm - iy as f64;

        let (ix, ix_next, sx) = if self.cyclic.cyclic_x {
            let ix = if self.cyclic.has_open_wrap_cell {
                (cx_norm.floor() as usize).min(self.nx - 1)
            } else {
                (cx_norm.floor() as usize).min(self.nx - 2)
            };
            let ix_next = if ix + 1 >= self.nx { 0 } else { ix + 1 };
            (ix, ix_next, cx_norm - ix as f64)
        } else {
            let ix = (cx_norm.floor() as usize).min(self.nx - 2);
            (ix, ix + 1, cx_norm - ix as f64)
        };

        Some((ix, ix_next, sx, iy, sy))
    }

    /// Return whether cell `(ix, iy)` is marked valid in `cell_valid`.
    #[inline]
    pub(crate) fn is_cell_valid(&self, ix: usize, iy: usize) -> bool {
        iy < self.cell_ny && ix < self.cell_nx && self.cell_valid[iy * self.cell_nx + ix]
    }

    /// Convert data `(x, y)` coordinates to computational `(cx, cy)` coordinates via binary search.
    #[inline]
    pub fn data_to_compc(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let cy = data_1d_to_compc(self.y_coords, y)?;
        let cx = self.cyclic.data_to_compc(self.x_coords, x)?;
        Some((cx, cy))
    }

    /// Convert computational `(cx, cy)` coordinates back to data `(x, y)` coordinates.
    #[inline]
    pub fn compc_to_data(&self, cx: f64, cy: f64) -> Option<(f64, f64)> {
        let (ix, _ix_next, sx, iy, sy) = self.resolve_cell(cx, cy)?;
        let dy_cell = self.y_coords[iy + 1] - self.y_coords[iy];
        let y = self.y_coords[iy] + sy * dy_cell;
        let x = if ix + 1 < self.nx {
            let dx_cell = self.x_coords[ix + 1] - self.x_coords[ix];
            self.x_coords[ix] + sx * dx_cell
        } else {
            self.x_coords[self.nx - 1] + sx * self.cyclic.wrap_dx
        };
        if x.is_finite() && y.is_finite() {
            Some((x, y))
        } else {
            None
        }
    }

    /// Evaluate bilinear display coordinates `(disp_x, disp_y)` at computational `(cx, cy)`,
    /// gated by `cell_valid`.
    #[inline]
    pub fn compc_to_display(&self, cx: f64, cy: f64) -> Option<(f64, f64)> {
        self.eval_display(cx, cy).map(|e| (e.disp_x, e.disp_y))
    }

    /// Evaluate display coordinates and `compc`-space Jacobian at `(cx, cy)` gated by `cell_valid`.
    #[inline]
    pub(crate) fn eval_display(&self, cx: f64, cy: f64) -> Option<DisplayEval> {
        let (ix, ix_next, sx, iy, sy) = self.resolve_cell(cx, cy)?;
        if !self.is_cell_valid(ix, iy) {
            return None;
        }
        let one_minus_sx = 1.0 - sx;
        let one_minus_sy = 1.0 - sy;

        let row0 = iy * self.nx;
        let row1 = row0 + self.nx;
        let d00 = (row0 + ix) * 2;
        let d01 = (row0 + ix_next) * 2;
        let d10 = (row1 + ix) * 2;
        let d11 = (row1 + ix_next) * 2;

        let p00x = self.display_grid[d00];
        let p00y = self.display_grid[d00 + 1];
        let p01x = self.display_grid[d01];
        let p01y = self.display_grid[d01 + 1];
        let p10x = self.display_grid[d10];
        let p10y = self.display_grid[d10 + 1];
        let p11x = self.display_grid[d11];
        let p11y = self.display_grid[d11 + 1];

        let disp_x = (p00x * one_minus_sx + p01x * sx) * one_minus_sy
            + (p10x * one_minus_sx + p11x * sx) * sy;
        let disp_y = (p00y * one_minus_sx + p01y * sx) * one_minus_sy
            + (p10y * one_minus_sx + p11y * sx) * sy;
        if !disp_x.is_finite() || !disp_y.is_finite() {
            return None;
        }

        let j00_c = (p01x - p00x) * one_minus_sy + (p11x - p10x) * sy;
        let j10_c = (p01y - p00y) * one_minus_sy + (p11y - p10y) * sy;
        let j01_c = (p10x - p00x) * one_minus_sx + (p11x - p01x) * sx;
        let j11_c = (p10y - p00y) * one_minus_sx + (p11y - p01y) * sx;

        let dx_cell = if ix + 1 < self.nx {
            self.x_coords[ix + 1] - self.x_coords[ix]
        } else {
            self.cyclic.wrap_dx
        };
        let dy_cell = self.y_coords[iy + 1] - self.y_coords[iy];

        Some(DisplayEval {
            disp_x,
            disp_y,
            j00_c,
            j01_c,
            j10_c,
            j11_c,
            dx_cell,
            dy_cell,
        })
    }

    /// Run damped 2D Newton stepping starting from `(start_cx, start_cy)` to invert
    /// `(target_dx, target_dy)` into computational coordinates.
    #[expect(
        clippy::too_many_arguments,
        reason = "Newton inversion helper takes unpacked display coordinates, initial guess, and convergence tolerances"
    )]
    fn newton_from_seed(
        &self,
        target_dx: f64,
        target_dy: f64,
        start_cx: f64,
        start_cy: f64,
        max_iters: usize,
        newton_max_cell_step: f64,
        newton_residual_sq_loose: f64,
    ) -> Option<(f64, f64, f64)> {
        let mut cx = self.normalize_cx(start_cx)?;
        let mut cy = self.normalize_cy(start_cy)?;
        let mut eval = self.eval_display(cx, cy)?;
        let mut rx = target_dx - eval.disp_x;
        let mut ry = target_dy - eval.disp_y;
        let mut r_sq = rx * rx + ry * ry;
        if !r_sq.is_finite() {
            return None;
        }
        if r_sq <= NEWTON_RESIDUAL_SQ_TIGHT {
            return Some((cx, cy, r_sq));
        }

        for _ in 0..max_iters {
            let det = eval.j00_c * eval.j11_c - eval.j01_c * eval.j10_c;
            if !det.is_finite() || det.abs() <= JACOBIAN_DET_EPS {
                break;
            }
            let inv_det = 1.0 / det;
            let mut dcx = (eval.j11_c * rx - eval.j01_c * ry) * inv_det;
            let mut dcy = (-eval.j10_c * rx + eval.j00_c * ry) * inv_det;
            if !dcx.is_finite() || !dcy.is_finite() {
                break;
            }
            let max_comp = dcx.abs().max(dcy.abs());
            if max_comp > newton_max_cell_step {
                let scale = newton_max_cell_step / max_comp;
                dcx *= scale;
                dcy *= scale;
            }

            let mut accepted = false;
            let mut alpha = 1.0;
            for _ in 0..8 {
                let cand_cx_raw = cx + alpha * dcx;
                let cand_cy_raw = cy + alpha * dcy;
                if let (Some(cand_cx), Some(cand_cy)) = (
                    self.normalize_cx(cand_cx_raw),
                    self.normalize_cy(cand_cy_raw),
                ) {
                    if let Some(cand_eval) = self.eval_display(cand_cx, cand_cy) {
                        let cand_rx = target_dx - cand_eval.disp_x;
                        let cand_ry = target_dy - cand_eval.disp_y;
                        let cand_r_sq = cand_rx * cand_rx + cand_ry * cand_ry;
                        if cand_r_sq.is_finite()
                            && (cand_r_sq < r_sq || cand_r_sq <= NEWTON_RESIDUAL_SQ_TIGHT)
                        {
                            cx = cand_cx;
                            cy = cand_cy;
                            eval = cand_eval;
                            rx = cand_rx;
                            ry = cand_ry;
                            r_sq = cand_r_sq;
                            accepted = true;
                            break;
                        }
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
            if r_sq <= NEWTON_RESIDUAL_SQ_TIGHT {
                return Some((cx, cy, r_sq));
            }
        }

        if r_sq <= newton_residual_sq_loose {
            Some((cx, cy, r_sq))
        } else {
            None
        }
    }

    /// Invert `(target_dx, target_dy)` via local damped 2D Newton across adjacent cells,
    /// without global cross-map jumping (safe during streamline integration near seams).
    #[expect(
        clippy::too_many_arguments,
        reason = "local coordinate inversion takes unpacked display coordinates, hint cell, and tolerance parameters"
    )]
    pub(crate) fn display_to_compc_local(
        &self,
        target_dx: f64,
        target_dy: f64,
        hint_cx: f64,
        hint_cy: f64,
        max_iters: usize,
        newton_max_cell_step: f64,
        newton_residual_sq_loose: f64,
    ) -> Option<(f64, f64)> {
        if !target_dx.is_finite() || !target_dy.is_finite() {
            return None;
        }
        let mut effective_max_step = newton_max_cell_step;
        if let (Some(hcx), Some(hcy)) = (self.normalize_cx(hint_cx), self.normalize_cy(hint_cy)) {
            if let Some(eval) = self.eval_display(hcx, hcy) {
                let rx = target_dx - eval.disp_x;
                let ry = target_dy - eval.disp_y;
                let r_sq = rx * rx + ry * ry;
                if r_sq.is_finite() && r_sq <= NEWTON_RESIDUAL_SQ_TIGHT {
                    return Some((hcx, hcy));
                }
                let det = eval.j00_c * eval.j11_c - eval.j01_c * eval.j10_c;
                if det.is_finite() && det.abs() > JACOBIAN_DET_EPS {
                    let inv_det = 1.0 / det;
                    let pred_dcx = (eval.j11_c * rx - eval.j01_c * ry) * inv_det;
                    let pred_dcy = (-eval.j10_c * rx + eval.j00_c * ry) * inv_det;
                    if pred_dcx.is_finite() && pred_dcy.is_finite() {
                        let pred_span = pred_dcx.abs().max(pred_dcy.abs());
                        let grid_bound =
                            (self.cell_nx.max(self.cell_ny) as f64).max(newton_max_cell_step);
                        if pred_span > effective_max_step {
                            effective_max_step = pred_span.min(grid_bound);
                        }
                        let pred_cx = if self.cyclic.cyclic_x {
                            self.normalize_cx(hcx + pred_dcx)
                        } else {
                            Some((hcx + pred_dcx).clamp(0.0, (self.nx - 1) as f64))
                        };
                        let pred_cy = (hcy + pred_dcy).clamp(0.0, (self.ny - 1) as f64);
                        if let Some(pcx) = pred_cx {
                            if let Some((cx, cy, _)) = self.newton_from_seed(
                                target_dx,
                                target_dy,
                                pcx,
                                pred_cy,
                                max_iters,
                                effective_max_step,
                                newton_residual_sq_loose,
                            ) {
                                return Some((cx, cy));
                            }
                        }
                    }
                }
            }
            if let Some((cx, cy, _)) = self.newton_from_seed(
                target_dx,
                target_dy,
                hcx,
                hcy,
                max_iters,
                effective_max_step,
                newton_residual_sq_loose,
            ) {
                return Some((cx, cy));
            }
        }
        let hint_ix = (hint_cx.floor() as isize).clamp(0, (self.cell_nx - 1) as isize);
        let hint_iy = (hint_cy.floor() as isize).clamp(0, (self.cell_ny - 1) as isize);
        for dy_off in -1_isize..=1 {
            let iy = hint_iy + dy_off;
            if iy < 0 || iy >= self.cell_ny as isize {
                continue;
            }
            for dx_off in -1_isize..=1 {
                if dx_off == 0 && dy_off == 0 {
                    continue;
                }
                let mut ix = hint_ix + dx_off;
                if self.cyclic.cyclic_x {
                    ix = ix.rem_euclid(self.cell_nx as isize);
                } else if ix < 0 || ix >= self.cell_nx as isize {
                    continue;
                }
                let ix_u = ix as usize;
                let iy_u = iy as usize;
                if !self.is_cell_valid(ix_u, iy_u) {
                    continue;
                }
                if let Some((cx, cy, _)) = self.newton_from_seed(
                    target_dx,
                    target_dy,
                    ix_u as f64 + 0.5,
                    iy_u as f64 + 0.5,
                    max_iters,
                    effective_max_step,
                    newton_residual_sq_loose,
                ) {
                    return Some((cx, cy));
                }
            }
        }
        None
    }

    /// Invert display coordinates `(dx, dy)` to computational `(cx, cy)` using local damped
    /// 2D Newton stepping across adjacent cells with a coarse valid-cell AABB fallback.
    #[expect(
        clippy::too_many_arguments,
        reason = "public display-to-grid inversion API exposes flat display coordinates, hints, and tolerance parameters"
    )]
    pub fn display_to_compc(
        &self,
        dx: f64,
        dy: f64,
        hint_ix: usize,
        hint_iy: usize,
        max_iters: usize,
        newton_max_cell_step: f64,
        newton_residual_sq_loose: f64,
    ) -> Option<(f64, f64)> {
        let hcx = (hint_ix.min(self.cell_nx - 1)) as f64 + 0.5;
        let hcy = (hint_iy.min(self.cell_ny - 1)) as f64 + 0.5;
        if let Some(res) = self.display_to_compc_local(
            dx,
            dy,
            hcx,
            hcy,
            max_iters,
            newton_max_cell_step,
            newton_residual_sq_loose,
        ) {
            return Some(res);
        }

        let mut best: Option<(f64, f64, f64)> = None;
        for iy in 0..self.cell_ny {
            let row0 = iy * self.nx;
            let row1 = row0 + self.nx;
            for ix in 0..self.cell_nx {
                if !self.is_cell_valid(ix, iy) {
                    continue;
                }
                let ix_next = if ix + 1 >= self.nx { 0 } else { ix + 1 };
                let d00 = (row0 + ix) * 2;
                let d01 = (row0 + ix_next) * 2;
                let d10 = (row1 + ix) * 2;
                let d11 = (row1 + ix_next) * 2;

                let x00 = self.display_grid[d00];
                let y00 = self.display_grid[d00 + 1];
                let x01 = self.display_grid[d01];
                let y01 = self.display_grid[d01 + 1];
                let x10 = self.display_grid[d10];
                let y10 = self.display_grid[d10 + 1];
                let x11 = self.display_grid[d11];
                let y11 = self.display_grid[d11 + 1];

                let min_x = x00.min(x01).min(x10).min(x11);
                let max_x = x00.max(x01).max(x10).max(x11);
                let min_y = y00.min(y01).min(y10).min(y11);
                let max_y = y00.max(y01).max(y10).max(y11);
                let pad_x = (max_x - min_x) * 0.25 + 1.0;
                let pad_y = (max_y - min_y) * 0.25 + 1.0;
                if dx < min_x - pad_x
                    || dx > max_x + pad_x
                    || dy < min_y - pad_y
                    || dy > max_y + pad_y
                {
                    continue;
                }
                if let Some((cx, cy, r_sq)) = self.newton_from_seed(
                    dx,
                    dy,
                    ix as f64 + 0.5,
                    iy as f64 + 0.5,
                    max_iters,
                    newton_max_cell_step,
                    newton_residual_sq_loose,
                ) {
                    if r_sq <= NEWTON_RESIDUAL_SQ_TIGHT {
                        return Some((cx, cy));
                    }
                    if best.is_none_or(|(_, _, prev_r)| r_sq < prev_r) {
                        best = Some((cx, cy, r_sq));
                    }
                }
            }
        }
        best.map(|(cx, cy, _)| (cx, cy))
    }

    /// Clip a segment `(x0, y0) -> (x1, y1)` analytically against viewport bounds `[vx0, vy0, vx1, vy1]`
    /// using the shared `ncl_curly` viewport clipper.
    #[inline]
    pub(crate) fn clip_to_viewport(
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        bounds: [f64; 4],
    ) -> Option<(f64, f64, bool)> {
        let [vx0, vy0, vx1, vy1] = bounds;
        if !viewport_contains(vx0, vy0, vx1, vy1, x0, y0) || !x1.is_finite() || !y1.is_finite() {
            return None;
        }
        let mut ex = x1;
        let mut ey = y1;
        let clipped = clip_display_step_to_viewport(x0, y0, &mut ex, &mut ey, vx0, vy0, vx1, vy1);
        Some((ex, ey, clipped))
    }

    /// Binary-search boundary clipping in up to `max_bisect_iters` (`<= 24`) steps between
    /// known-valid `(start_dx, start_dy, start_cx, start_cy)` and candidate `(end_dx, end_dy)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "boundary bisection helper takes unpacked grid endpoints, predicate, and iteration tolerances"
    )]
    pub(crate) fn bisect_boundary<F>(
        &self,
        start_dx: f64,
        start_dy: f64,
        start_cx: f64,
        start_cy: f64,
        end_dx: f64,
        end_dy: f64,
        max_bisect_iters: usize,
        max_newton_iters: usize,
        newton_max_cell_step: f64,
        newton_residual_sq_loose: f64,
        max_jump_px: f64,
        mut extra_valid: F,
    ) -> Option<(f64, f64, f64, f64)>
    where
        F: FnMut(f64, f64) -> bool,
    {
        let iters = max_bisect_iters.min(24);
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        let mut best: Option<(f64, f64, f64, f64)> = None;
        let mut hint_cx = start_cx;
        let mut hint_cy = start_cy;

        for _ in 0..iters {
            let mid = 0.5 * (lo + hi);
            let mx = start_dx + mid * (end_dx - start_dx);
            let my = start_dy + mid * (end_dy - start_dy);
            let mut ok = false;
            if let Some((mcx, mcy)) = self.display_to_compc_local(
                mx,
                my,
                hint_cx,
                hint_cy,
                max_newton_iters,
                newton_max_cell_step,
                newton_residual_sq_loose,
            ) {
                if let Some(eval) = self.eval_display(mcx, mcy) {
                    let step_dist = fast_hypot(eval.disp_x - start_dx, eval.disp_y - start_dy);
                    if step_dist.is_finite() && step_dist <= max_jump_px && extra_valid(mcx, mcy) {
                        ok = true;
                        hint_cx = mcx;
                        hint_cy = mcy;
                        best = Some((eval.disp_x, eval.disp_y, mcx, mcy));
                    }
                }
            }
            if ok {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        best
    }
}

/// Bilinearly sample a 2D scalar field `(ny, nx)` on a rectilinear `(x_coords, y_coords)` grid
/// at a flat `(P, 2)` array of data coordinates. Out-of-bounds or non-finite samples yield `f64::NAN`.
pub fn sample_rectilinear_field_array(
    field: &[f64],
    x_coords: &[f64],
    y_coords: &[f64],
    points: &[f64],
    cyclic_x: bool,
    period_x: f64,
) -> Result<Vec<f64>, NclStreamError> {
    validate_strictly_increasing(x_coords, "x_coords")?;
    validate_strictly_increasing(y_coords, "y_coords")?;
    let nx = x_coords.len();
    let ny = y_coords.len();
    let expected = ny
        .checked_mul(nx)
        .ok_or_else(|| NclStreamError::new("field dimensions overflow"))?;
    if field.len() != expected {
        return Err(NclStreamError::new("field shape does not match (ny, nx)"));
    }
    if !points.len().is_multiple_of(2) {
        return Err(NclStreamError::new("points must have shape (P, 2) or (2,)"));
    }

    let cyclic = CyclicAxisSpec::from_coords(x_coords, cyclic_x, period_x)?;

    let sample_one = |px: f64, py: f64| -> f64 {
        let Some(cy) = data_1d_to_compc(y_coords, py) else {
            return f64::NAN;
        };
        let Some((ix, ix_next, sx)) = cyclic.resolve_data_x(x_coords, px) else {
            return f64::NAN;
        };

        let iy = (cy.floor() as usize).min(ny - 2);
        let sy = cy - iy as f64;
        let a00 = field[iy * nx + ix];
        let a01 = field[iy * nx + ix_next];
        let a10 = field[(iy + 1) * nx + ix];
        let a11 = field[(iy + 1) * nx + ix_next];
        let val = (a00 * (1.0 - sx) + a01 * sx) * (1.0 - sy) + (a10 * (1.0 - sx) + a11 * sx) * sy;
        if val.is_finite() {
            val
        } else {
            f64::NAN
        }
    };

    let point_count = points.len() / 2;
    let mut output = vec![f64::NAN; point_count];
    if point_count >= PARALLEL_SAMPLE_THRESHOLD {
        output
            .par_chunks_mut(512)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let start = chunk_idx * 512;
                for (offset, out_val) in out_chunk.iter_mut().enumerate() {
                    let idx = start + offset;
                    *out_val = sample_one(points[idx * 2], points[idx * 2 + 1]);
                }
            });
    } else {
        for (idx, out_val) in output.iter_mut().enumerate() {
            *out_val = sample_one(points[idx * 2], points[idx * 2 + 1]);
        }
    }
    Ok(output)
}

#[inline]
fn normalized_edge_sq(dx: f64, dy: f64, data_step: f64) -> f64 {
    let ndx = dx / data_step;
    let ndy = dy / data_step;
    ndx * ndx + ndy * ndy
}

#[inline(always)]
fn edge_within_viewport_frac(
    edx: f64,
    edy: f64,
    inv_span_x: f64,
    inv_span_y: f64,
    seam_viewport_frac_sq: f64,
) -> bool {
    let fx = edx * inv_span_x;
    let fy = edy * inv_span_y;
    let vp_sq = fx * fx + fy * fy;
    vp_sq.is_finite() && vp_sq <= seam_viewport_frac_sq
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "normalized seam-edge accumulator takes unpacked neighbor coordinates and running edge statistics"
)]
fn update_adj_normalized_edge_stats(
    display_grid: &[f64],
    i0_node: usize,
    i1_node: usize,
    adj_data_step: f64,
    dx: f64,
    dy: f64,
    has_adj: &mut bool,
    reversed: &mut bool,
    max_adj_norm_sq: &mut f64,
) {
    let i0 = i0_node * 2;
    let i1 = i1_node * 2;
    let adx = display_grid[i1] - display_grid[i0];
    let ady = display_grid[i1 + 1] - display_grid[i0 + 1];
    if adx.is_finite() && ady.is_finite() {
        let adj_norm_sq = normalized_edge_sq(adx, ady, adj_data_step);
        if adj_norm_sq.is_finite() && adj_norm_sq > 0.0 {
            *has_adj = true;
            if edge_dot_nonpositive(dx, dy, adx, ady) {
                *reversed = true;
            }
            if adj_norm_sq > *max_adj_norm_sq {
                *max_adj_norm_sq = adj_norm_sq;
            }
        }
    }
}

#[cold]
#[expect(
    clippy::too_many_arguments,
    reason = "horizontal rectilinear seam-edge detector takes unpacked grid slices, cell indices, and viewport limits"
)]
fn is_horizontal_rectilinear_seam_edge(
    display_grid: &[f64],
    nx: usize,
    iy: usize,
    ix: usize,
    dx_steps: &[f64],
    dx: f64,
    dy: f64,
    norm_sq: f64,
    global_lim_sq: f64,
    inv_span_x: f64,
    inv_span_y: f64,
    has_open_wrap_cell: bool,
    seam_ratio_limit_sq: f64,
    seam_viewport_frac_sq: f64,
) -> bool {
    if !dx.is_finite() || !dy.is_finite() {
        return true;
    }
    let cell_nx = dx_steps.len();
    let row_base = iy * nx;
    let mut has_possible_adj = false;
    let mut has_adj = false;
    let mut reversed = false;
    let mut max_adj_norm_sq = 0.0_f64;

    let is_wrap_edge = has_open_wrap_cell && ix + 1 == cell_nx;
    if ix > 0 {
        has_possible_adj = true;
        let prev_cell = ix - 1;
        update_adj_normalized_edge_stats(
            display_grid,
            row_base + prev_cell,
            row_base + prev_cell + 1,
            dx_steps[prev_cell],
            dx,
            dy,
            &mut has_adj,
            &mut reversed,
            &mut max_adj_norm_sq,
        );
    }
    let right_cell = if is_wrap_edge {
        (nx >= 2).then_some(0)
    } else {
        (ix + 1 < cell_nx).then_some(ix + 1)
    };
    if let Some(next_cell) = right_cell {
        has_possible_adj = true;
        let next_i1 = if has_open_wrap_cell && next_cell + 1 == cell_nx {
            row_base
        } else {
            row_base + next_cell + 1
        };
        update_adj_normalized_edge_stats(
            display_grid,
            row_base + next_cell,
            next_i1,
            dx_steps[next_cell],
            dx,
            dy,
            &mut has_adj,
            &mut reversed,
            &mut max_adj_norm_sq,
        );
    }

    finalize_seam_edge(
        dx,
        dy,
        norm_sq,
        inv_span_x,
        inv_span_y,
        has_adj,
        reversed,
        max_adj_norm_sq,
        seam_ratio_limit_sq,
        seam_viewport_frac_sq,
        has_possible_adj && norm_sq > global_lim_sq,
    )
}

#[cold]
#[expect(
    clippy::too_many_arguments,
    reason = "vertical rectilinear seam-edge detector takes unpacked grid slices, cell indices, and viewport limits"
)]
fn is_vertical_rectilinear_seam_edge(
    display_grid: &[f64],
    nx: usize,
    iy: usize,
    ix: usize,
    dy_steps: &[f64],
    dx: f64,
    dy: f64,
    norm_sq: f64,
    global_lim_sq: f64,
    inv_span_x: f64,
    inv_span_y: f64,
    seam_ratio_limit_sq: f64,
    seam_viewport_frac_sq: f64,
) -> bool {
    if !dx.is_finite() || !dy.is_finite() {
        return true;
    }
    let cell_ny = dy_steps.len();
    let mut has_possible_adj = false;
    let mut has_adj = false;
    let mut reversed = false;
    let mut max_adj_norm_sq = 0.0_f64;

    if iy > 0 {
        has_possible_adj = true;
        update_adj_normalized_edge_stats(
            display_grid,
            (iy - 1) * nx + ix,
            iy * nx + ix,
            dy_steps[iy - 1],
            dx,
            dy,
            &mut has_adj,
            &mut reversed,
            &mut max_adj_norm_sq,
        );
    }
    if iy + 1 < cell_ny {
        has_possible_adj = true;
        update_adj_normalized_edge_stats(
            display_grid,
            (iy + 1) * nx + ix,
            (iy + 2) * nx + ix,
            dy_steps[iy + 1],
            dx,
            dy,
            &mut has_adj,
            &mut reversed,
            &mut max_adj_norm_sq,
        );
    }

    finalize_seam_edge(
        dx,
        dy,
        norm_sq,
        inv_span_x,
        inv_span_y,
        has_adj,
        reversed,
        max_adj_norm_sq,
        seam_ratio_limit_sq,
        seam_viewport_frac_sq,
        has_possible_adj && norm_sq > global_lim_sq,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "rectilinear edge chunk worker takes unpacked grid slices, row range, and seam thresholds"
)]
fn collect_rectilinear_edge_chunk(
    display_grid: &[f64],
    ny: usize,
    nx: usize,
    dx_steps: &[f64],
    dy_steps: &[f64],
    y_start: usize,
    y_end: usize,
    has_open_wrap_cell: bool,
) -> EdgeChunkStats {
    let rows = y_end - y_start;
    let v_rows = y_end.min(ny - 1).saturating_sub(y_start);
    let mut h_sq = Vec::with_capacity(rows * dx_steps.len());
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
            min_x = min_x.min(prev_x);
            max_x = max_x.max(prev_x);
            min_y = min_y.min(prev_y);
            max_y = max_y.max(prev_y);
        }
        for ix in 1..nx {
            let cx = row[ix * 2];
            let cy = row[ix * 2 + 1];
            let cur_fin = cx.is_finite() && cy.is_finite();
            if cur_fin {
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);
                if prev_fin {
                    let sq = normalized_edge_sq(cx - prev_x, cy - prev_y, dx_steps[ix - 1]);
                    if sq.is_finite() && sq > 0.0 {
                        h_sq.push(sq);
                    }
                }
            }
            prev_x = cx;
            prev_y = cy;
            prev_fin = cur_fin;
        }
        if has_open_wrap_cell && prev_fin && first_fin {
            let sq = normalized_edge_sq(first_x - prev_x, first_y - prev_y, dx_steps[nx - 1]);
            if sq.is_finite() && sq > 0.0 {
                h_sq.push(sq);
            }
        }

        if iy + 1 < ny {
            let next_offset = (iy + 1) * nx * 2;
            let next_row = &display_grid[next_offset..next_offset + nx * 2];
            let dy_step = dy_steps[iy];
            for ix in 0..nx {
                let p0x = row[ix * 2];
                let p0y = row[ix * 2 + 1];
                let p1x = next_row[ix * 2];
                let p1y = next_row[ix * 2 + 1];
                let sq = normalized_edge_sq(p1x - p0x, p1y - p0y, dy_step);
                if sq.is_finite() && sq > 0.0 {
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

/// Compute per-cell validity mask `(ny - 1, cell_nx)` for a rectilinear mapped display grid
/// using default [`SeamDetectionConfig`] thresholds.
///
/// Display edge lengths are normalized by their data-axis intervals (`disp_len / data_step`)
/// before ratio comparisons so legitimate non-uniform coordinate jumps are preserved while
/// projection seams and folds remain masked. For closed periodic grids (`has_open_wrap_cell ==
/// false`), `cell_nx = nx - 1`; for open periodic grids, `cell_nx = nx`.
pub fn compute_rectilinear_display_cell_valid(
    display_grid: &[f64],
    x_coords: &[f64],
    y_coords: &[f64],
    cyclic_x: bool,
    period_x: f64,
) -> Result<Vec<bool>, NclStreamError> {
    compute_rectilinear_display_cell_valid_with_config(
        display_grid,
        x_coords,
        y_coords,
        cyclic_x,
        period_x,
        SeamDetectionConfig::default(),
    )
}

/// Compute per-cell validity mask `(ny - 1, cell_nx)` for a rectilinear mapped display grid
/// with explicit [`SeamDetectionConfig`] thresholds.
pub fn compute_rectilinear_display_cell_valid_with_config(
    display_grid: &[f64],
    x_coords: &[f64],
    y_coords: &[f64],
    cyclic_x: bool,
    period_x: f64,
    config: SeamDetectionConfig,
) -> Result<Vec<bool>, NclStreamError> {
    config.validate()?;
    validate_strictly_increasing(x_coords, "x_coords")?;
    validate_strictly_increasing(y_coords, "y_coords")?;
    let nx = x_coords.len();
    let ny = y_coords.len();
    let expected = ny
        .checked_mul(nx)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| NclStreamError::new("display_grid dimensions overflow"))?;
    if display_grid.len() != expected {
        return Err(NclStreamError::new(
            "display_grid must have shape (ny, nx, 2)",
        ));
    }

    let cyclic = CyclicAxisSpec::from_coords(x_coords, cyclic_x, period_x)?;
    let has_open_wrap_cell = cyclic.cyclic_x && cyclic.has_open_wrap_cell;
    let cell_nx = cyclic.cell_nx(nx);
    let cell_ny = ny - 1;

    let mut dx_steps = Vec::with_capacity(cell_nx);
    for ix in 0..(nx - 1) {
        dx_steps.push(x_coords[ix + 1] - x_coords[ix]);
    }
    if has_open_wrap_cell {
        dx_steps.push(cyclic.wrap_dx);
    }
    let mut dy_steps = Vec::with_capacity(cell_ny);
    for iy in 0..cell_ny {
        dy_steps.push(y_coords[iy + 1] - y_coords[iy]);
    }

    let total_cells = cell_ny
        .checked_mul(cell_nx)
        .ok_or_else(|| NclStreamError::new("cell_valid dimensions overflow"))?;
    let use_parallel = total_cells >= PARALLEL_CELL_VALID_THRESHOLD;
    let seam_ratio_limit = config.seam_ratio_limit;
    let seam_ratio_limit_sq = seam_ratio_limit * seam_ratio_limit;
    let seam_viewport_frac_sq = config.seam_viewport_frac * config.seam_viewport_frac;

    let SeamBaselines {
        h_lim_sq,
        v_lim_sq,
        inv_span_x,
        inv_span_y,
    } = compute_seam_baselines(ny, use_parallel, seam_ratio_limit, 0.0, |y_start, y_end| {
        collect_rectilinear_edge_chunk(
            display_grid,
            ny,
            nx,
            &dx_steps,
            &dy_steps,
            y_start,
            y_end,
            has_open_wrap_cell,
        )
    });

    let mut cell_valid = vec![false; total_cells];

    let eval_row = |iy: usize, row_out: &mut [bool]| {
        let top_row = &display_grid[iy * nx * 2..(iy + 1) * nx * 2];
        let bot_row = &display_grid[(iy + 1) * nx * 2..(iy + 2) * nx * 2];
        let dy_step = dy_steps[iy];

        let mut p00x = top_row[0];
        let mut p00y = top_row[1];
        let mut p10x = bot_row[0];
        let mut p10y = bot_row[1];
        let mut left_fin =
            p00x.is_finite() && p00y.is_finite() && p10x.is_finite() && p10y.is_finite();

        for (ix, out_flag) in row_out.iter_mut().enumerate() {
            let ix_next = if has_open_wrap_cell && ix + 1 == nx {
                0
            } else {
                ix + 1
            };
            let p01x = top_row[ix_next * 2];
            let p01y = top_row[ix_next * 2 + 1];
            let p11x = bot_row[ix_next * 2];
            let p11y = bot_row[ix_next * 2 + 1];
            let right_fin =
                p01x.is_finite() && p01y.is_finite() && p11x.is_finite() && p11y.is_finite();

            if left_fin && right_fin {
                let dx_step = dx_steps[ix];
                let top_dx = p01x - p00x;
                let top_dy = p01y - p00y;
                let bot_dx = p11x - p10x;
                let bot_dy = p11y - p10y;
                let left_dx = p10x - p00x;
                let left_dy = p10y - p00y;
                let right_dx = p11x - p01x;
                let right_dy = p11y - p01y;

                let top_norm_sq = normalized_edge_sq(top_dx, top_dy, dx_step);
                let bot_norm_sq = normalized_edge_sq(bot_dx, bot_dy, dx_step);
                let left_norm_sq = normalized_edge_sq(left_dx, left_dy, dy_step);
                let right_norm_sq = normalized_edge_sq(right_dx, right_dy, dy_step);

                let top_fast = top_norm_sq.is_finite()
                    && top_norm_sq <= h_lim_sq
                    && edge_within_viewport_frac(
                        top_dx,
                        top_dy,
                        inv_span_x,
                        inv_span_y,
                        seam_viewport_frac_sq,
                    );
                let bot_fast = bot_norm_sq.is_finite()
                    && bot_norm_sq <= h_lim_sq
                    && edge_within_viewport_frac(
                        bot_dx,
                        bot_dy,
                        inv_span_x,
                        inv_span_y,
                        seam_viewport_frac_sq,
                    );
                let left_fast = left_norm_sq.is_finite()
                    && left_norm_sq <= v_lim_sq
                    && edge_within_viewport_frac(
                        left_dx,
                        left_dy,
                        inv_span_x,
                        inv_span_y,
                        seam_viewport_frac_sq,
                    );
                let right_fast = right_norm_sq.is_finite()
                    && right_norm_sq <= v_lim_sq
                    && edge_within_viewport_frac(
                        right_dx,
                        right_dy,
                        inv_span_x,
                        inv_span_y,
                        seam_viewport_frac_sq,
                    );

                if top_fast && bot_fast && left_fast && right_fast {
                    *out_flag = true;
                } else {
                    let seam = (!top_fast
                        && is_horizontal_rectilinear_seam_edge(
                            display_grid,
                            nx,
                            iy,
                            ix,
                            &dx_steps,
                            top_dx,
                            top_dy,
                            top_norm_sq,
                            h_lim_sq,
                            inv_span_x,
                            inv_span_y,
                            has_open_wrap_cell,
                            seam_ratio_limit_sq,
                            seam_viewport_frac_sq,
                        ))
                        || (!bot_fast
                            && is_horizontal_rectilinear_seam_edge(
                                display_grid,
                                nx,
                                iy + 1,
                                ix,
                                &dx_steps,
                                bot_dx,
                                bot_dy,
                                bot_norm_sq,
                                h_lim_sq,
                                inv_span_x,
                                inv_span_y,
                                has_open_wrap_cell,
                                seam_ratio_limit_sq,
                                seam_viewport_frac_sq,
                            ))
                        || (!left_fast
                            && is_vertical_rectilinear_seam_edge(
                                display_grid,
                                nx,
                                iy,
                                ix,
                                &dy_steps,
                                left_dx,
                                left_dy,
                                left_norm_sq,
                                v_lim_sq,
                                inv_span_x,
                                inv_span_y,
                                seam_ratio_limit_sq,
                                seam_viewport_frac_sq,
                            ))
                        || (!right_fast
                            && is_vertical_rectilinear_seam_edge(
                                display_grid,
                                nx,
                                iy,
                                ix_next,
                                &dy_steps,
                                right_dx,
                                right_dy,
                                right_norm_sq,
                                v_lim_sq,
                                inv_span_x,
                                inv_span_y,
                                seam_ratio_limit_sq,
                                seam_viewport_frac_sq,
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
