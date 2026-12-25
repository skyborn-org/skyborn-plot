//! NCL-faithful vector field pre-normalization, cell bitmasks, and 16/12/9-point Bessel
//! (`FBESL`/`FQUAD`) interpolation with automatic 4-point bilinear (`FDLI`) fallback.

use crate::ncl_curly::fast_hypot;

use super::grid::RectilinearDisplayGrid;
use super::{InterpolationMode, NclStreamError, StreamlineConfig};

const CELL_VALID: u8 = 0x01;
const CELL_VISITED: u8 = 0x02;
const CELL_ARROW: u8 = 0x04;
const ZERO_MAG_EPS: f64 = 1e-30;

#[derive(Clone, Copy)]
enum AxisStencil {
    Four([usize; 4], f64),
    Three([usize; 3], f64),
    Two([usize; 2], f64),
}

impl AxisStencil {
    #[inline]
    fn from_cell(idx: usize, n: usize, cyclic: bool, has_open_wrap_cell: bool, s: f64) -> Self {
        if cyclic {
            if has_open_wrap_cell {
                if n >= 4 {
                    let im1 = if idx == 0 { n - 1 } else { idx - 1 };
                    let ip1 = (idx + 1) % n;
                    let ip2 = (idx + 2) % n;
                    Self::Four([im1, idx, ip1, ip2], s)
                } else {
                    let ip1 = (idx + 1) % n;
                    Self::Two([idx, ip1], s)
                }
            } else if n >= 3 {
                // Closed periodic grid (e.g., 0..360 where node n - 1 duplicates node 0):
                // unique period is n - 1 so ix = 0 wraps left to n - 2 and ix = n - 2 wraps right to 1.
                let im1 = if idx == 0 { n - 2 } else { idx - 1 };
                let ip1 = idx + 1;
                let ip2 = if idx + 2 < n { idx + 2 } else { 1 };
                Self::Four([im1, idx, ip1, ip2], s)
            } else {
                Self::Two([0, 1], s)
            }
        } else if idx >= 1 && idx + 2 < n {
            Self::Four([idx - 1, idx, idx + 1, idx + 2], s)
        } else if n >= 3 && idx == 0 {
            Self::Three([0, 1, 2], s - 1.0)
        } else if n >= 3 && idx + 2 == n {
            Self::Three([n - 3, n - 2, n - 1], s)
        } else {
            Self::Two([idx, idx + 1], s)
        }
    }

    #[inline]
    fn indices(&self) -> &[usize] {
        match self {
            Self::Four(arr, _) => arr,
            Self::Three(arr, _) => arr,
            Self::Two(arr, _) => arr,
        }
    }

    #[inline]
    fn eval_values(&self, vals: &[f64]) -> f64 {
        match *self {
            Self::Four(_, x) => fbesl(vals[0], vals[1], vals[2], vals[3], x),
            Self::Three(_, t) => fquad(vals[0], vals[1], vals[2], t),
            Self::Two(_, s) => vals[0] + s * (vals[1] - vals[0]),
        }
    }
}

/// NCAR/NCL 4-point Bessel interpolation (`FBESL`).
#[inline(always)]
pub(crate) fn fbesl(zm1: f64, z: f64, zp1: f64, zp2: f64, dz: f64) -> f64 {
    z + dz
        * (zp1 - z
            + 0.25
                * (dz - 1.0)
                * ((zp2 - zp1 - z + zm1)
                    + (2.0 / 3.0) * (dz - 0.5) * (zp2 - 3.0 * zp1 + 3.0 * z - zm1)))
}

/// NCAR/NCL 3-point quadratic interpolation (`FQUAD`).
#[inline(always)]
pub(crate) fn fquad(a: f64, b: f64, c: f64, t: f64) -> f64 {
    b + t * (0.5 * (c - a) + t * (0.5 * (a + c) - b))
}

/// NCAR/NCL 4-point bilinear interpolation (`FDLI`).
#[inline(always)]
pub(crate) fn fdli(a00: f64, a01: f64, a10: f64, a11: f64, sx: f64, sy: f64) -> f64 {
    (a00 * (1.0 - sx) + a01 * sx) * (1.0 - sy) + (a10 * (1.0 - sx) + a11 * sx) * sy
}

/// Pre-normalized nodal `(u, v)` vector field paired with raw vectors and per-cell bitmasks.
pub(crate) struct VectorField2D {
    pub(crate) nx: usize,
    pub(crate) ny: usize,
    pub(crate) cell_nx: usize,
    pub(crate) cell_ny: usize,
    pub(crate) cyclic_x: bool,
    pub(crate) has_open_wrap_cell: bool,
    u_norm: Vec<f64>,
    v_norm: Vec<f64>,
    u_raw: Vec<f64>,
    v_raw: Vec<f64>,
    cell_bits: Vec<u8>,
}

impl VectorField2D {
    /// Validate shapes, pre-normalize nodal `(u, v)` to unit direction (`VNML = 1.0`),
    /// apply `min_magnitude`/`max_magnitude` gates, and populate per-cell validity bits.
    pub(crate) fn new(
        u: &[f64],
        v: &[f64],
        grid: &RectilinearDisplayGrid<'_>,
        config: &StreamlineConfig,
    ) -> Result<Self, NclStreamError> {
        let nx = grid.nx;
        let ny = grid.ny;
        let n_nodes = ny * nx;
        if u.len() != n_nodes || v.len() != n_nodes {
            return Err(NclStreamError::new(
                "u and v must have shape (ny, nx) matching y_coords and x_coords",
            ));
        }

        let mut u_norm = vec![f64::NAN; n_nodes];
        let mut v_norm = vec![f64::NAN; n_nodes];
        let mut u_raw = vec![f64::NAN; n_nodes];
        let mut v_raw = vec![f64::NAN; n_nodes];

        let min_mag = config.min_magnitude;
        let max_mag = config.max_magnitude;

        for idx in 0..n_nodes {
            let ux = u[idx];
            let vy = v[idx];
            if !ux.is_finite() || !vy.is_finite() {
                continue;
            }
            let mag = fast_hypot(ux, vy);
            if !mag.is_finite() {
                continue;
            }
            if let Some(lo) = min_mag {
                if mag < lo {
                    continue;
                }
            }
            if let Some(hi) = max_mag {
                if mag > hi {
                    continue;
                }
            }
            if mag <= ZERO_MAG_EPS {
                // Finite zero node allowed when min_magnitude does not exclude zero:
                // keeps duv smooth near vortex/saddle nodes without erasing neighboring cells.
                u_norm[idx] = 0.0;
                v_norm[idx] = 0.0;
                u_raw[idx] = 0.0;
                v_raw[idx] = 0.0;
            } else {
                let inv = 1.0 / mag;
                u_norm[idx] = ux * inv;
                v_norm[idx] = vy * inv;
                u_raw[idx] = ux;
                v_raw[idx] = vy;
            }
        }

        let cell_nx = grid.cell_nx;
        let cell_ny = grid.cell_ny;
        let mut cell_bits = vec![0u8; cell_ny * cell_nx];
        for iy in 0..cell_ny {
            let row0 = iy * nx;
            let row1 = row0 + nx;
            for ix in 0..cell_nx {
                if !grid.is_cell_valid(ix, iy) {
                    continue;
                }
                let ix_next = if ix + 1 >= nx { 0 } else { ix + 1 };
                let ok = u_norm[row0 + ix].is_finite()
                    && u_norm[row0 + ix_next].is_finite()
                    && u_norm[row1 + ix].is_finite()
                    && u_norm[row1 + ix_next].is_finite();
                if ok {
                    cell_bits[iy * cell_nx + ix] = CELL_VALID;
                }
            }
        }

        Ok(Self {
            nx,
            ny,
            cell_nx,
            cell_ny,
            cyclic_x: grid.cyclic.cyclic_x,
            has_open_wrap_cell: grid.cyclic.has_open_wrap_cell,
            u_norm,
            v_norm,
            u_raw,
            v_raw,
            cell_bits,
        })
    }

    #[inline]
    pub(crate) fn is_cell_valid(&self, ix: usize, iy: usize) -> bool {
        iy < self.cell_ny
            && ix < self.cell_nx
            && (self.cell_bits[iy * self.cell_nx + ix] & CELL_VALID) != 0
    }

    #[inline]
    pub(crate) fn is_cell_visited(&self, ix: usize, iy: usize) -> bool {
        iy < self.cell_ny
            && ix < self.cell_nx
            && (self.cell_bits[iy * self.cell_nx + ix] & CELL_VISITED) != 0
    }

    #[inline]
    pub(crate) fn mark_cell_visited(&mut self, ix: usize, iy: usize) {
        if iy < self.cell_ny && ix < self.cell_nx {
            self.cell_bits[iy * self.cell_nx + ix] |= CELL_VISITED;
        }
    }

    #[inline]
    pub(crate) fn is_cell_arrowed(&self, ix: usize, iy: usize) -> bool {
        iy < self.cell_ny
            && ix < self.cell_nx
            && (self.cell_bits[iy * self.cell_nx + ix] & CELL_ARROW) != 0
    }

    #[inline]
    pub(crate) fn mark_cell_arrowed(&mut self, ix: usize, iy: usize) {
        if iy < self.cell_ny && ix < self.cell_nx {
            self.cell_bits[iy * self.cell_nx + ix] |= CELL_ARROW;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn interp_pair_in_cell(
        &self,
        u_arr: &[f64],
        v_arr: &[f64],
        ix: usize,
        ix_next: usize,
        sx: f64,
        iy: usize,
        sy: f64,
        mode: InterpolationMode,
    ) -> Option<(f64, f64)> {
        if !self.is_cell_valid(ix, iy) {
            return None;
        }

        if matches!(mode, InterpolationMode::Bessel) {
            let x_sten =
                AxisStencil::from_cell(ix, self.nx, self.cyclic_x, self.has_open_wrap_cell, sx);
            let y_sten = AxisStencil::from_cell(iy, self.ny, false, false, sy);
            let x_idx = x_sten.indices();
            let y_idx = y_sten.indices();

            let mut all_finite = true;
            let mut row_u = [0.0_f64; 4];
            let mut row_v = [0.0_f64; 4];
            let mut col_u = [0.0_f64; 4];
            let mut col_v = [0.0_f64; 4];

            'stencil_check: for (ry, &ny_i) in y_idx.iter().enumerate() {
                let row_base = ny_i * self.nx;
                for (rx, &nx_i) in x_idx.iter().enumerate() {
                    let u_val = u_arr[row_base + nx_i];
                    let v_val = v_arr[row_base + nx_i];
                    if !u_val.is_finite() || !v_val.is_finite() {
                        all_finite = false;
                        break 'stencil_check;
                    }
                    col_u[rx] = u_val;
                    col_v[rx] = v_val;
                }
                row_u[ry] = x_sten.eval_values(&col_u[..x_idx.len()]);
                row_v[ry] = x_sten.eval_values(&col_v[..x_idx.len()]);
            }

            if all_finite {
                let u_out = y_sten.eval_values(&row_u[..y_idx.len()]);
                let v_out = y_sten.eval_values(&row_v[..y_idx.len()]);
                if u_out.is_finite() && v_out.is_finite() {
                    return Some((u_out, v_out));
                }
            }
        }

        let row0 = iy * self.nx;
        let row1 = row0 + self.nx;
        let u00 = u_arr[row0 + ix];
        let u01 = u_arr[row0 + ix_next];
        let u10 = u_arr[row1 + ix];
        let u11 = u_arr[row1 + ix_next];
        let v00 = v_arr[row0 + ix];
        let v01 = v_arr[row0 + ix_next];
        let v10 = v_arr[row1 + ix];
        let v11 = v_arr[row1 + ix_next];
        if !u00.is_finite()
            || !u01.is_finite()
            || !u10.is_finite()
            || !u11.is_finite()
            || !v00.is_finite()
            || !v01.is_finite()
            || !v10.is_finite()
            || !v11.is_finite()
        {
            return None;
        }
        let u_lin = fdli(u00, u01, u10, u11, sx, sy);
        let v_lin = fdli(v00, v01, v10, v11, sx, sy);
        if u_lin.is_finite() && v_lin.is_finite() {
            Some((u_lin, v_lin))
        } else {
            None
        }
    }

    /// Interpolate pre-normalized `(du, dv)` at `(ix, ix_next, sx, iy, sy)`.
    #[inline]
    pub(crate) fn interp_norm_cell(
        &self,
        ix: usize,
        ix_next: usize,
        sx: f64,
        iy: usize,
        sy: f64,
        mode: InterpolationMode,
    ) -> Option<(f64, f64)> {
        self.interp_pair_in_cell(&self.u_norm, &self.v_norm, ix, ix_next, sx, iy, sy, mode)
    }

    /// Interpolate raw `(u_raw, v_raw)` at `(ix, ix_next, sx, iy, sy)`.
    #[inline]
    pub(crate) fn interp_raw_cell(
        &self,
        ix: usize,
        ix_next: usize,
        sx: f64,
        iy: usize,
        sy: f64,
        mode: InterpolationMode,
    ) -> Option<(f64, f64)> {
        self.interp_pair_in_cell(&self.u_raw, &self.v_raw, ix, ix_next, sx, iy, sy, mode)
    }
}
