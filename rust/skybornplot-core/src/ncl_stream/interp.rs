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
    fn weights(&self) -> [f64; 4] {
        match *self {
            Self::Four(_, x) => {
                let a = 0.25 * x * (x - 1.0);
                let b = a * ((2.0 / 3.0) * (x - 0.5));
                [a - b, (1.0 - x) - a + 3.0 * b, x - a - 3.0 * b, a + b]
            }
            Self::Three(_, t) => [0.5 * t * (t - 1.0), 1.0 - t * t, 0.5 * t * (t + 1.0), 0.0],
            Self::Two(_, s) => [1.0 - s, s, 0.0, 0.0],
        }
    }
}

/// NCAR/NCL 4-point Bessel interpolation (`FBESL`).
#[cfg(test)]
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
#[cfg(test)]
#[inline(always)]
pub(crate) fn fquad(a: f64, b: f64, c: f64, t: f64) -> f64 {
    b + t * (0.5 * (c - a) + t * (0.5 * (a + c) - b))
}

/// Pre-normalized nodal `(u, v)` vector field paired with domain-max-scaled raw vectors and per-cell bitmasks.
pub(crate) struct VectorField2D {
    pub(crate) nx: usize,
    pub(crate) ny: usize,
    pub(crate) cell_nx: usize,
    pub(crate) cell_ny: usize,
    pub(crate) cyclic_x: bool,
    pub(crate) has_open_wrap_cell: bool,
    u_norm: Vec<f64>,
    v_norm: Vec<f64>,
    u_scaled: Vec<f64>,
    v_scaled: Vec<f64>,
    cell_bits: Vec<u8>,
}

impl VectorField2D {
    /// Validate shapes, pre-normalize nodal `(u, v)` to unit direction (`VNML = 1.0`),
    /// store scale-invariant raw vectors (`u / max_mag`, `v / max_mag`),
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
        let mut u_scaled = vec![f64::NAN; n_nodes];
        let mut v_scaled = vec![f64::NAN; n_nodes];

        let min_mag = config.min_magnitude;
        let max_mag_gate = config.max_magnitude;
        let mut domain_max_mag = 0.0_f64;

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
            if let Some(hi) = max_mag_gate {
                if mag > hi {
                    continue;
                }
            }
            u_scaled[idx] = ux;
            v_scaled[idx] = vy;
            if mag > domain_max_mag {
                domain_max_mag = mag;
            }
        }

        if domain_max_mag > 0.0 {
            let zero_cutoff = ZERO_MAG_EPS * domain_max_mag;
            let use_inv_max = (1e-300..=1e300).contains(&domain_max_mag);
            let inv_max = if use_inv_max {
                1.0 / domain_max_mag
            } else {
                0.0
            };
            for idx in 0..n_nodes {
                let ux = u_scaled[idx];
                if !ux.is_finite() {
                    continue;
                }
                let vy = v_scaled[idx];
                let mag = fast_hypot(ux, vy);
                if mag <= zero_cutoff {
                    // Finite zero node allowed when min_magnitude does not exclude zero:
                    // keeps duv smooth near vortex/saddle nodes without erasing neighboring cells.
                    u_norm[idx] = 0.0;
                    v_norm[idx] = 0.0;
                    u_scaled[idx] = 0.0;
                    v_scaled[idx] = 0.0;
                } else {
                    u_norm[idx] = ux / mag;
                    v_norm[idx] = vy / mag;
                    if use_inv_max {
                        u_scaled[idx] = ux * inv_max;
                        v_scaled[idx] = vy * inv_max;
                    } else {
                        u_scaled[idx] = ux / domain_max_mag;
                        v_scaled[idx] = vy / domain_max_mag;
                    }
                }
            }
        } else {
            for idx in 0..n_nodes {
                if u_scaled[idx].is_finite() {
                    u_norm[idx] = 0.0;
                    v_norm[idx] = 0.0;
                    u_scaled[idx] = 0.0;
                    v_scaled[idx] = 0.0;
                }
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
            u_scaled,
            v_scaled,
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

    /// Fused single-pass interpolation of both pre-normalized `(du, dv)` and scale-invariant raw
    /// `(u_scaled, v_scaled)` plus local stencil magnitude scale `raw_scale` at `(ix, ix_next, sx, iy, sy)`.
    #[inline]
    pub(crate) fn interp_norm_and_raw_cell(
        &self,
        ix: usize,
        ix_next: usize,
        sx: f64,
        iy: usize,
        sy: f64,
        mode: InterpolationMode,
    ) -> Option<((f64, f64), (f64, f64), f64)> {
        if !self.is_cell_valid(ix, iy) {
            return None;
        }

        if matches!(mode, InterpolationMode::Bessel) {
            let x_sten =
                AxisStencil::from_cell(ix, self.nx, self.cyclic_x, self.has_open_wrap_cell, sx);
            let y_sten = AxisStencil::from_cell(iy, self.ny, false, false, sy);
            let x_idx = x_sten.indices();
            let y_idx = y_sten.indices();
            let wx = x_sten.weights();
            let wy = y_sten.weights();

            let mut all_finite = true;
            let mut du = 0.0_f64;
            let mut dv = 0.0_f64;
            let mut us = 0.0_f64;
            let mut vs = 0.0_f64;
            let mut raw_scale = 0.0_f64;

            'stencil_check: for (ry, &ny_i) in y_idx.iter().enumerate() {
                let row_base = ny_i * self.nx;
                let mut ru_n = 0.0_f64;
                let mut rv_n = 0.0_f64;
                let mut ru_s = 0.0_f64;
                let mut rv_s = 0.0_f64;
                for (rx, &nx_i) in x_idx.iter().enumerate() {
                    let k = row_base + nx_i;
                    let un = self.u_norm[k];
                    let vn = self.v_norm[k];
                    if !un.is_finite() || !vn.is_finite() {
                        all_finite = false;
                        break 'stencil_check;
                    }
                    let us_k = self.u_scaled[k];
                    let vs_k = self.v_scaled[k];
                    raw_scale = raw_scale.max(us_k.abs()).max(vs_k.abs());
                    let w = wx[rx];
                    ru_n += w * un;
                    rv_n += w * vn;
                    ru_s += w * us_k;
                    rv_s += w * vs_k;
                }
                let wy_r = wy[ry];
                du += wy_r * ru_n;
                dv += wy_r * rv_n;
                us += wy_r * ru_s;
                vs += wy_r * rv_s;
            }

            if all_finite && du.is_finite() && dv.is_finite() && us.is_finite() && vs.is_finite() {
                return Some(((du, dv), (us, vs), raw_scale));
            }
        }

        let row0 = iy * self.nx;
        let row1 = row0 + self.nx;
        let k00 = row0 + ix;
        let k01 = row0 + ix_next;
        let k10 = row1 + ix;
        let k11 = row1 + ix_next;

        let u00 = self.u_norm[k00];
        let u01 = self.u_norm[k01];
        let u10 = self.u_norm[k10];
        let u11 = self.u_norm[k11];
        let v00 = self.v_norm[k00];
        let v01 = self.v_norm[k01];
        let v10 = self.v_norm[k10];
        let v11 = self.v_norm[k11];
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

        let us00 = self.u_scaled[k00];
        let us01 = self.u_scaled[k01];
        let us10 = self.u_scaled[k10];
        let us11 = self.u_scaled[k11];
        let vs00 = self.v_scaled[k00];
        let vs01 = self.v_scaled[k01];
        let vs10 = self.v_scaled[k10];
        let vs11 = self.v_scaled[k11];
        let raw_scale = us00
            .abs()
            .max(us01.abs())
            .max(us10.abs())
            .max(us11.abs())
            .max(vs00.abs())
            .max(vs01.abs())
            .max(vs10.abs())
            .max(vs11.abs());

        let omsx = 1.0 - sx;
        let omsy = 1.0 - sy;
        let w00 = omsx * omsy;
        let w01 = sx * omsy;
        let w10 = omsx * sy;
        let w11 = sx * sy;

        let du = w00 * u00 + w01 * u01 + w10 * u10 + w11 * u11;
        let dv = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11;
        let us = w00 * us00 + w01 * us01 + w10 * us10 + w11 * us11;
        let vs = w00 * vs00 + w01 * vs01 + w10 * vs10 + w11 * vs11;
        if du.is_finite() && dv.is_finite() && us.is_finite() && vs.is_finite() {
            Some(((du, dv), (us, vs), raw_scale))
        } else {
            None
        }
    }

    /// Interpolate pre-normalized `(du, dv)` at `(ix, ix_next, sx, iy, sy)`.
    #[cfg(test)]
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
        self.interp_norm_and_raw_cell(ix, ix_next, sx, iy, sy, mode)
            .map(|(norm, _, _)| norm)
    }
}
