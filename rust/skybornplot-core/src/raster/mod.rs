//! Pure-Rust inverse screen-space geographic rasterizer for high-resolution regular,
//! reduced/octahedral Gaussian, and HEALPix grids.

use std::fmt;

use rayon::prelude::*;

use crate::common::rgba::values_to_rgba_slice;

pub mod healpix;
pub mod projections;
pub mod samplers;

#[cfg(test)]
mod tests;

pub use healpix::{
    ang2pix_nest, ang2pix_ring, pix2ang_nest, pix2ang_ring, HealpixOrdering, HealpixSampler,
};
pub use projections::BuiltinProjection;
pub use samplers::{RectilinearSampler, ReducedGaussianSampler};

/// Error returned when a rasterization kernel receives invalid grid, projection, or config input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RasterError {
    /// Human-readable description of the validation error.
    pub message: String,
}

impl RasterError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for RasterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RasterError {}

impl From<&str> for RasterError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

impl From<String> for RasterError {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

/// Resampling strategy used when mapping screen pixel centers onto source grids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplingMode {
    /// Lookup the owning cell value at `(lon, lat)` without cross-cell smoothing.
    Nearest,
    /// Bilinear interpolation within rectilinear or reduced Gaussian rings (`NaN`-safe).
    Bilinear,
}

/// Validated configuration controlling inverse projection and raster resampling behavior.
///
/// All numerical tolerances, iteration caps, and parallelization cutoffs live on this struct
/// so no hidden heuristic constants exist inside the kernels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterConfig {
    /// Resampling mode applied by [`GeoGridSampler`] implementations.
    pub sampling: SamplingMode,
    /// Whether longitudes wrap modulo `period_x` across the periodic seam.
    pub cyclic_x: bool,
    /// Longitude period in degrees (typically `360.0`).
    pub period_x: f64,
    /// Maximum Newton-Raphson iterations for iterative inverse projections (`>= 1`).
    pub newton_max_iter: usize,
    /// Convergence tolerance in radians for iterative inverse projections (`> 0`).
    pub newton_tol: f64,
    /// Threshold near projection poles/singularities in radians/meters (`> 0`).
    pub polar_eps: f64,
    /// Relative spacing tolerance for O(1) uniform rectilinear axis indexing (`>= 0`).
    pub uniform_grid_tol: f64,
    /// Minimum total pixels `width * height` before scanline Rayon parallelism activates.
    pub parallel_min_pixels: usize,
}

impl Default for RasterConfig {
    fn default() -> Self {
        Self {
            sampling: SamplingMode::Nearest,
            cyclic_x: true,
            period_x: 360.0,
            newton_max_iter: 16,
            newton_tol: 1e-11,
            polar_eps: 1e-12,
            uniform_grid_tol: 1e-9,
            parallel_min_pixels: 16_384,
        }
    }
}

impl RasterConfig {
    /// Validate configuration bounds before executing raster kernels.
    pub fn validate(&self) -> Result<(), RasterError> {
        if !self.period_x.is_finite() || self.period_x <= 0.0 {
            return Err(RasterError::new("period_x must be finite and positive"));
        }
        if self.newton_max_iter < 1 {
            return Err(RasterError::new("newton_max_iter must be >= 1"));
        }
        if !self.newton_tol.is_finite() || self.newton_tol <= 0.0 {
            return Err(RasterError::new("newton_tol must be finite and positive"));
        }
        if !self.polar_eps.is_finite() || self.polar_eps <= 0.0 {
            return Err(RasterError::new("polar_eps must be finite and positive"));
        }
        if !self.uniform_grid_tol.is_finite() || self.uniform_grid_tol < 0.0 {
            return Err(RasterError::new(
                "uniform_grid_tol must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Inverse projection interface mapping projected coordinates `(x, y)` to `(lon_deg, lat_deg)`.
pub trait InverseProjection: Sync {
    /// Map projected coordinate `(x, y)` to `(lon_deg, lat_deg)`, returning `None` outside domain.
    fn inverse(&self, x: f64, y: f64, cfg: &RasterConfig) -> Option<(f64, f64)>;
}

/// Spherical/geographic grid sampling interface returning `(sampled_value, owning_cell_id)`.
pub trait GeoGridSampler: Sync {
    /// Sample grid value and source cell identifier at geographic `(lon_deg, lat_deg)`.
    ///
    /// Returns `(f64::NAN, -1)` for masked or out-of-domain coordinates.
    fn sample(&self, lon_deg: f64, lat_deg: f64, cfg: &RasterConfig) -> (f64, i64);
}

/// Output buffers produced by [`rasterize_projected`] and [`rasterize_lonlat_grid`].
#[derive(Debug, Clone, PartialEq)]
pub struct RasterOutput {
    /// Flat row-major `(height, width)` sampled field values with `f64::NAN` outside mask/domain.
    pub values: Vec<f64>,
    /// Optional flat row-major `(height, width)` source cell IDs (`-1` outside mask/domain).
    pub cell_ids: Option<Vec<i64>>,
}

fn validate_raster_dims(width: usize, height: usize) -> Result<usize, RasterError> {
    if width == 0 || height == 0 {
        return Err(RasterError::new("width and height must be positive"));
    }
    width
        .checked_mul(height)
        .ok_or_else(|| RasterError::new("raster pixel count overflows usize"))
}

#[inline]
fn eval_scanline_projected<P: InverseProjection, S: GeoGridSampler>(
    row: usize,
    width: usize,
    x0: f64,
    dx: f64,
    y0: f64,
    dy: f64,
    proj: &P,
    sampler: &S,
    cfg: &RasterConfig,
    val_row: &mut [f64],
    mut id_row: Option<&mut [i64]>,
) {
    let y = y0 + ((row as f64) + 0.5) * dy;
    for col in 0..width {
        let x = x0 + ((col as f64) + 0.5) * dx;
        let (val, cid) = match proj.inverse(x, y, cfg) {
            Some((lon_deg, lat_deg)) => sampler.sample(lon_deg, lat_deg, cfg),
            None => (f64::NAN, -1),
        };
        val_row[col] = val;
        if let Some(ids) = id_row.as_deref_mut() {
            ids[col] = cid;
        }
    }
}

#[inline]
fn run_scanlines<F>(
    width: usize,
    n_pix: usize,
    emit_cell_ids: bool,
    cfg: &RasterConfig,
    row_fn: F,
) -> RasterOutput
where
    F: Fn(usize, &mut [f64], Option<&mut [i64]>) + Sync,
{
    let mut values = vec![f64::NAN; n_pix];
    let mut cell_ids = if emit_cell_ids {
        Some(vec![-1i64; n_pix])
    } else {
        None
    };

    if n_pix >= cfg.parallel_min_pixels {
        if let Some(ids_buf) = cell_ids.as_mut() {
            values
                .par_chunks_exact_mut(width)
                .zip(ids_buf.par_chunks_exact_mut(width))
                .enumerate()
                .for_each(|(row, (vrow, irow))| row_fn(row, vrow, Some(irow)));
        } else {
            values
                .par_chunks_exact_mut(width)
                .enumerate()
                .for_each(|(row, vrow)| row_fn(row, vrow, None));
        }
    } else if let Some(ids_buf) = cell_ids.as_mut() {
        for (row, (vrow, irow)) in values
            .chunks_exact_mut(width)
            .zip(ids_buf.chunks_exact_mut(width))
            .enumerate()
        {
            row_fn(row, vrow, Some(irow));
        }
    } else {
        for (row, vrow) in values.chunks_exact_mut(width).enumerate() {
            row_fn(row, vrow, None);
        }
    }

    RasterOutput { values, cell_ids }
}

/// Rasterize any [`GeoGridSampler`] over a target projection extent `[x0, y0, x1, y1]`.
pub fn rasterize_projected<P: InverseProjection, S: GeoGridSampler>(
    proj: &P,
    sampler: &S,
    width: usize,
    height: usize,
    extent: [f64; 4],
    emit_cell_ids: bool,
    cfg: &RasterConfig,
) -> Result<RasterOutput, RasterError> {
    cfg.validate()?;
    let n_pix = validate_raster_dims(width, height)?;
    let [x0, y0, x1, y1] = extent;
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return Err(RasterError::new("extent coordinates must be finite"));
    }
    if x0 == x1 || y0 == y1 {
        return Err(RasterError::new("extent width and height must be non-zero"));
    }

    let dx = (x1 - x0) / (width as f64);
    let dy = (y1 - y0) / (height as f64);
    Ok(run_scanlines(
        width,
        n_pix,
        emit_cell_ids,
        cfg,
        |row, vrow, irow| {
            eval_scanline_projected(row, width, x0, dx, y0, dy, proj, sampler, cfg, vrow, irow);
        },
    ))
}

#[inline]
fn eval_scanline_lonlat<S: GeoGridSampler>(
    sampler: &S,
    lon_row: &[f64],
    lat_row: &[f64],
    cfg: &RasterConfig,
    val_row: &mut [f64],
    mut id_row: Option<&mut [i64]>,
) {
    for col in 0..lon_row.len() {
        let lon = lon_row[col];
        let lat = lat_row[col];
        let (val, cid) = if lon.is_finite() && lat.is_finite() {
            sampler.sample(lon, lat, cfg)
        } else {
            (f64::NAN, -1)
        };
        val_row[col] = val;
        if let Some(ids) = id_row.as_deref_mut() {
            ids[col] = cid;
        }
    }
}

/// Rasterize any [`GeoGridSampler`] over caller-supplied `(height, width)` lon/lat grids.
pub fn rasterize_lonlat_grid<S: GeoGridSampler>(
    sampler: &S,
    lon_deg: &[f64],
    lat_deg: &[f64],
    width: usize,
    height: usize,
    emit_cell_ids: bool,
    cfg: &RasterConfig,
) -> Result<RasterOutput, RasterError> {
    cfg.validate()?;
    let n_pix = validate_raster_dims(width, height)?;
    if lon_deg.len() != n_pix || lat_deg.len() != n_pix {
        return Err(RasterError::new(
            "lon_deg and lat_deg must each match width * height",
        ));
    }

    Ok(run_scanlines(
        width,
        n_pix,
        emit_cell_ids,
        cfg,
        |row, vrow, irow| {
            let start = row * width;
            let end = start + width;
            eval_scanline_lonlat(
                sampler,
                &lon_deg[start..end],
                &lat_deg[start..end],
                cfg,
                vrow,
                irow,
            );
        },
    ))
}

#[inline]
fn eval_edge_row(
    row: usize,
    width: usize,
    height: usize,
    cell_ids: &[i64],
    edge_rgba: [u8; 4],
    dst_row: &mut [u8],
) {
    let base = row * width;
    for col in 0..width {
        let id = cell_ids[base + col];
        let is_edge = if id >= 0 {
            let right_diff = col + 1 < width && {
                let nb = cell_ids[base + col + 1];
                nb >= 0 && nb != id
            };
            let down_diff = row + 1 < height && {
                let nb = cell_ids[(row + 1) * width + col];
                nb >= 0 && nb != id
            };
            right_diff || down_diff
        } else {
            false
        };
        let out_off = col * 4;
        if is_edge {
            dst_row[out_off..out_off + 4].copy_from_slice(&edge_rgba);
        } else {
            dst_row[out_off..out_off + 4].copy_from_slice(&[0, 0, 0, 0]);
        }
    }
}

/// Detect screen-space neighbor cell-ID transitions into a transparent-background RGBA buffer.
pub fn build_cell_edge_rgba(
    cell_ids: &[i64],
    width: usize,
    height: usize,
    edge_rgba: [u8; 4],
    cfg: &RasterConfig,
) -> Result<Vec<u8>, RasterError> {
    cfg.validate()?;
    let n_pix = validate_raster_dims(width, height)?;
    if cell_ids.len() != n_pix {
        return Err(RasterError::new(
            "cell_ids length must match width * height",
        ));
    }
    let out_len = n_pix
        .checked_mul(4)
        .ok_or_else(|| RasterError::new("edge RGBA buffer overflows usize"))?;
    let mut out = vec![0u8; out_len];
    let row_bytes = width * 4;
    if n_pix >= cfg.parallel_min_pixels {
        out.par_chunks_exact_mut(row_bytes)
            .enumerate()
            .for_each(|(row, dst_row)| {
                eval_edge_row(row, width, height, cell_ids, edge_rgba, dst_row);
            });
    } else {
        for (row, dst_row) in out.chunks_exact_mut(row_bytes).enumerate() {
            eval_edge_row(row, width, height, cell_ids, edge_rgba, dst_row);
        }
    }
    Ok(out)
}

/// Convert scalar raster output into a packed `(height, width, 4)` RGBA `u8` buffer.
pub fn values_to_rgba(
    values: &[f64],
    vmin: f64,
    vmax: f64,
    lut: &[u8],
    alpha: f64,
    cfg: &RasterConfig,
) -> Result<Vec<u8>, RasterError> {
    cfg.validate()?;
    values_to_rgba_slice(values, vmin, vmax, lut, alpha, cfg.parallel_min_pixels)
        .map_err(RasterError::new)
}
