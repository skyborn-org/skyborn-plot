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

/// Interpolated scale-invariant raw vector sample, active stencil magnitude scale, and
/// coupled directional coherence `duv in [0, 1]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CellVectorSample {
    pub(crate) u_scaled: f64,
    pub(crate) v_scaled: f64,
    pub(crate) raw_scale: f64,
    pub(crate) duv: f64,
}

/// Domain-max-scaled nodal `(u, v)` vector field paired with per-cell bitmasks.
pub(crate) struct VectorField2D {
    pub(crate) nx: usize,
    pub(crate) ny: usize,
    pub(crate) cell_nx: usize,
    pub(crate) cell_ny: usize,
    pub(crate) cyclic_x: bool,
    pub(crate) has_open_wrap_cell: bool,
    u_scaled: Vec<f64>,
    v_scaled: Vec<f64>,
    cell_bits: Vec<u8>,
}

impl VectorField2D {
    /// Validate shapes, store scale-invariant raw vectors (`u / max_mag`, `v / max_mag`),
    /// apply `min_magnitude`/`max_magnitude` gates, and populate per-cell validity bits.
    pub(crate) fn new(
        u: &[f64],
        v: &[f64],
        grid: &RectilinearDisplayGrid<'_>,
        config: &StreamlineConfig,
    ) -> Result<Self, NclStreamError> {
        let (field, _) = Self::build_scaled(
            u,
            v,
            grid.nx,
            grid.ny,
            grid.cell_nx,
            grid.cell_ny,
            grid.cyclic.cyclic_x,
            grid.cyclic.has_open_wrap_cell,
            config.min_magnitude,
            config.max_magnitude,
            Some(grid),
        )?;
        Ok(field)
    }

    /// Build a scaled nodal vector field directly from rectilinear 1D axes without a
    /// pre-mapped display mesh (used by screen-space LIC kernels).
    pub(crate) fn from_rectilinear(
        u: &[f64],
        v: &[f64],
        nx: usize,
        ny: usize,
        cyclic: super::grid::CyclicAxisSpec,
    ) -> Result<(Self, f64), NclStreamError> {
        Self::build_scaled(
            u,
            v,
            nx,
            ny,
            cyclic.cell_nx(nx),
            ny.saturating_sub(1),
            cyclic.cyclic_x,
            cyclic.has_open_wrap_cell,
            None,
            None,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "scaled interpolator constructor takes unpacked field slices, grid coordinates, and scaling parameters"
    )]
    fn build_scaled(
        u: &[f64],
        v: &[f64],
        nx: usize,
        ny: usize,
        cell_nx: usize,
        cell_ny: usize,
        cyclic_x: bool,
        has_open_wrap_cell: bool,
        min_mag: Option<f64>,
        max_mag_gate: Option<f64>,
        grid: Option<&RectilinearDisplayGrid<'_>>,
    ) -> Result<(Self, f64), NclStreamError> {
        let n_nodes = ny
            .checked_mul(nx)
            .ok_or_else(|| NclStreamError::new("vector field dimensions overflow"))?;
        if u.len() != n_nodes || v.len() != n_nodes {
            return Err(NclStreamError::new(
                "u and v must have shape (ny, nx) matching y_coords and x_coords",
            ));
        }

        let mut u_scaled = vec![f64::NAN; n_nodes];
        let mut v_scaled = vec![f64::NAN; n_nodes];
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
            let zero_cutoff_sq = zero_cutoff * zero_cutoff;
            let use_inv_max = (1e-300..=1e300).contains(&domain_max_mag);
            let use_sq_zero = (1e-120..=1e120).contains(&domain_max_mag);
            let inv_max = if use_inv_max {
                1.0 / domain_max_mag
            } else {
                0.0
            };
            let scale_node = |ux_slot: &mut f64, vy_slot: &mut f64| {
                let ux = *ux_slot;
                if !ux.is_finite() {
                    return;
                }
                let vy = *vy_slot;
                let is_zero = if use_sq_zero {
                    ux * ux + vy * vy <= zero_cutoff_sq
                } else {
                    fast_hypot(ux, vy) <= zero_cutoff
                };
                if is_zero {
                    // Finite zero node allowed when min_magnitude does not exclude zero:
                    // keeps duv smooth near vortex/saddle nodes without erasing neighboring cells.
                    *ux_slot = 0.0;
                    *vy_slot = 0.0;
                } else if use_inv_max {
                    *ux_slot = ux * inv_max;
                    *vy_slot = vy * inv_max;
                } else {
                    *ux_slot = ux / domain_max_mag;
                    *vy_slot = vy / domain_max_mag;
                }
            };
            if n_nodes >= 16_384 {
                const NODE_CHUNK: usize = 512;
                crate::common::parallel::for_each_chunks_mut_2(
                    &mut u_scaled,
                    NODE_CHUNK,
                    &mut v_scaled,
                    NODE_CHUNK,
                    &|_chunk_idx, u_chunk, v_chunk| {
                        for (ux, vy) in u_chunk.iter_mut().zip(v_chunk.iter_mut()) {
                            scale_node(ux, vy);
                        }
                    },
                );
            } else {
                for (ux, vy) in u_scaled.iter_mut().zip(v_scaled.iter_mut()) {
                    scale_node(ux, vy);
                }
            }
        } else {
            for idx in 0..n_nodes {
                if u_scaled[idx].is_finite() {
                    u_scaled[idx] = 0.0;
                    v_scaled[idx] = 0.0;
                }
            }
        }

        let mut cell_bits = vec![0u8; cell_ny * cell_nx];
        for iy in 0..cell_ny {
            let row0 = iy * nx;
            let row1 = row0 + nx;
            for ix in 0..cell_nx {
                if let Some(g) = grid {
                    if !g.is_cell_valid(ix, iy) {
                        continue;
                    }
                }
                let ix_next = if ix + 1 >= nx { 0 } else { ix + 1 };
                let ok = u_scaled[row0 + ix].is_finite()
                    && u_scaled[row0 + ix_next].is_finite()
                    && u_scaled[row1 + ix].is_finite()
                    && u_scaled[row1 + ix_next].is_finite();
                if ok {
                    cell_bits[iy * cell_nx + ix] = CELL_VALID;
                }
            }
        }

        Ok((
            Self {
                nx,
                ny,
                cell_nx,
                cell_ny,
                cyclic_x,
                has_open_wrap_cell,
                u_scaled,
                v_scaled,
                cell_bits,
            },
            domain_max_mag,
        ))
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

    /// Interpolate scale-invariant raw `(u_scaled, v_scaled)`, active-weight `raw_scale`,
    /// and coupled directional coherence `duv` at `(ix, ix_next, sx, iy, sy)`.
    ///
    /// In Bessel mode, monotone 4-corner bilinear fallback guards against negative-sidelobe
    /// sign reversal or stalling, and stencil magnitude scaling is weighted by active weights so
    /// zero-weight outer nodes cannot inflate `raw_scale`.
    #[inline]
    pub(crate) fn interp_norm_and_raw_cell(
        &self,
        ix: usize,
        ix_next: usize,
        sx: f64,
        iy: usize,
        sy: f64,
        mode: InterpolationMode,
    ) -> Option<CellVectorSample> {
        if !self.is_cell_valid(ix, iy) {
            return None;
        }

        let row0 = iy * self.nx;
        let row1 = row0 + self.nx;
        let k00 = row0 + ix;
        let k01 = row0 + ix_next;
        let k10 = row1 + ix;
        let k11 = row1 + ix_next;

        let us00 = self.u_scaled[k00];
        let us01 = self.u_scaled[k01];
        let us10 = self.u_scaled[k10];
        let us11 = self.u_scaled[k11];
        let vs00 = self.v_scaled[k00];
        let vs01 = self.v_scaled[k01];
        let vs10 = self.v_scaled[k10];
        let vs11 = self.v_scaled[k11];
        if !us00.is_finite()
            || !us01.is_finite()
            || !us10.is_finite()
            || !us11.is_finite()
            || !vs00.is_finite()
            || !vs01.is_finite()
            || !vs10.is_finite()
            || !vs11.is_finite()
        {
            return None;
        }

        let omsx = 1.0 - sx;
        let omsy = 1.0 - sy;
        let w00 = omsx * omsy;
        let w01 = sx * omsy;
        let w10 = omsx * sy;
        let w11 = sx * sy;

        let u_lin = w00 * us00 + w01 * us01 + w10 * us10 + w11 * us11;
        let v_lin = w00 * vs00 + w01 * vs01 + w10 * vs10 + w11 * vs11;
        if !u_lin.is_finite() || !v_lin.is_finite() {
            return None;
        }

        let s00 = fast_hypot(us00, vs00);
        let s01 = fast_hypot(us01, vs01);
        let s10 = fast_hypot(us10, vs10);
        let s11 = fast_hypot(us11, vs11);
        let s_lin = w00 * s00 + w01 * s01 + w10 * s10 + w11 * s11;
        let lin_raw_scale = (w00 * us00.abs().max(vs00.abs()))
            .max(w01 * us01.abs().max(vs01.abs()))
            .max(w10 * us10.abs().max(vs10.abs()))
            .max(w11 * us11.abs().max(vs11.abs()));

        let mut us_eff = u_lin;
        let mut vs_eff = v_lin;
        let mut raw_scale = lin_raw_scale;

        if matches!(mode, InterpolationMode::Bessel) {
            let x_sten =
                AxisStencil::from_cell(ix, self.nx, self.cyclic_x, self.has_open_wrap_cell, sx);
            let y_sten = AxisStencil::from_cell(iy, self.ny, false, false, sy);
            let x_idx = x_sten.indices();
            let y_idx = y_sten.indices();
            let wx = x_sten.weights();
            let wy = y_sten.weights();

            let mut all_finite = true;
            let mut us = 0.0_f64;
            let mut vs = 0.0_f64;
            let mut bessel_raw_scale = 0.0_f64;

            'stencil_check: for (ry, &ny_i) in y_idx.iter().enumerate() {
                let row_base = ny_i * self.nx;
                let wy_r = wy[ry];
                let wy_abs = wy_r.abs();
                let mut ru_s = 0.0_f64;
                let mut rv_s = 0.0_f64;
                for (rx, &nx_i) in x_idx.iter().enumerate() {
                    let k = row_base + nx_i;
                    let us_k = self.u_scaled[k];
                    let vs_k = self.v_scaled[k];
                    if !us_k.is_finite() || !vs_k.is_finite() {
                        all_finite = false;
                        break 'stencil_check;
                    }
                    let wx_r = wx[rx];
                    let w_abs = wx_r.abs() * wy_abs;
                    bessel_raw_scale = bessel_raw_scale.max(w_abs * us_k.abs().max(vs_k.abs()));
                    ru_s += wx_r * us_k;
                    rv_s += wx_r * vs_k;
                }
                us += wy_r * ru_s;
                vs += wy_r * rv_s;
            }

            if all_finite && us.is_finite() && vs.is_finite() {
                let u_min = us00.min(us01).min(us10).min(us11);
                let u_max = us00.max(us01).max(us10).max(us11);
                let v_min = vs00.min(vs01).min(vs10).min(vs11);
                let v_max = vs00.max(vs01).max(vs10).max(vs11);

                let u_same_sign = u_min > 0.0 || u_max < 0.0;
                let v_same_sign = v_min > 0.0 || v_max < 0.0;
                let u_undershoot =
                    (u_min > 0.0 && us < 0.5 * u_min) || (u_max < 0.0 && us > 0.5 * u_max);
                let v_undershoot =
                    (v_min > 0.0 && vs < 0.5 * v_min) || (v_max < 0.0 && vs > 0.5 * v_max);
                let (reversed_vs_lin, speed_collapsed) = if s_lin > 0.0 {
                    let bx = us / s_lin;
                    let by = vs / s_lin;
                    let lx = u_lin / s_lin;
                    let ly = v_lin / s_lin;
                    let reversed = (u_lin != 0.0 || v_lin != 0.0) && (bx * lx + by * ly) <= 0.0;
                    let collapsed = (u_same_sign || v_same_sign)
                        && (bx * bx + by * by) < 0.25 * (lx * lx + ly * ly);
                    (reversed, collapsed)
                } else {
                    (false, false)
                };

                if !u_undershoot && !v_undershoot && !reversed_vs_lin && !speed_collapsed {
                    us_eff = us;
                    vs_eff = vs;
                    raw_scale = bessel_raw_scale;
                }
            }
        }

        let duv = if s_lin > 0.0 {
            let rx = us_eff / s_lin;
            let ry = vs_eff / s_lin;
            let ratio_sq = rx * rx + ry * ry;
            if ratio_sq.is_finite() {
                ratio_sq.min(1.0)
            } else {
                1.0
            }
        } else {
            0.0
        };

        Some(CellVectorSample {
            u_scaled: us_eff,
            v_scaled: vs_eff,
            raw_scale,
            duv,
        })
    }

    /// Interpolate normalized unit direction `(du, dv)` at `(ix, ix_next, sx, iy, sy)`.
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
        let s = self.interp_norm_and_raw_cell(ix, ix_next, sx, iy, sy, mode)?;
        let mag = fast_hypot(s.u_scaled, s.v_scaled);
        if mag > 0.0 && mag.is_finite() {
            Some((s.u_scaled / mag, s.v_scaled / mag))
        } else {
            Some((0.0, 0.0))
        }
    }
}
