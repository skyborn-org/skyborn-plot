//! Pure-Rust `rayon`-parallel Line Integral Convolution (LIC) kernel reusing
//! `ncl_stream` interpolation and `raster` inverse projections.

use std::f64::consts::PI;

use crate::common::parallel::{for_each_chunks_mut, for_each_chunks_mut_2};

use crate::common::prng::splitmix64_f64;
use crate::common::rgba::map_scalar_to_rgba_lut;
use crate::ncl_curly::fast_hypot;
use crate::ncl_stream::grid::{data_1d_to_compc, validate_strictly_increasing, CyclicAxisSpec};
use crate::ncl_stream::interp::VectorField2D;
use crate::ncl_stream::InterpolationMode;
use crate::raster::{BuiltinProjection, InverseProjection, RasterConfig};

/// Golden-ratio mixer constant separating per-row deterministic PRNG seeds.
const ROW_SEED_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// Blend mode used to composite LIC flow texture with a color-mapped scalar field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LicBlendMode {
    /// Hue-preserving luminance modulation centered at mid-texture (`0.5`).
    Luminance,
    /// W3C soft-light compositing producing gentle contrast across mid-tones.
    SoftLight,
    /// Multiplicative modulation emphasizing bright streaks against saturated colors.
    Multiply,
}

impl LicBlendMode {
    /// Parse a blend mode name (`"luminance"`, `"soft_light"`, or `"multiply"`).
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "luminance" => Ok(Self::Luminance),
            "soft_light" | "soft-light" | "softlight" => Ok(Self::SoftLight),
            "multiply" => Ok(Self::Multiply),
            _ => Err(format!(
                "unsupported blend_mode {value:?}; expected 'luminance', 'soft_light', or 'multiply'"
            )),
        }
    }
}

/// Validated configuration controlling LIC RK2 integration, contrast stretching, and blending.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LicConfig {
    /// Total convolution kernel length in samples (`>= 3`).
    pub kernel_length: usize,
    /// RK2 advection step length in screen pixels (`> 0`).
    pub step_px: f64,
    /// Speed floor below which a valid pixel is treated as stagnant (`>= 0`).
    pub stagnation_eps: f64,
    /// Lower percentile for linear contrast stretching in `[0, 100)`.
    pub contrast_low_pct: f64,
    /// Upper percentile for linear contrast stretching in `(contrast_low_pct, 100]`.
    pub contrast_high_pct: f64,
    /// Compositing mode applied when combining LIC texture with scalar colors.
    pub blend_mode: LicBlendMode,
    /// Texture modulation strength in `[0, 1]`.
    pub blend_strength: f64,
    /// Deterministic PRNG seed for the input noise texture.
    pub seed: u64,
    /// Vector interpolation mode (`Bessel` or `Linear`).
    pub interpolation: InterpolationMode,
    /// Whether the horizontal data coordinate wraps periodically with period `period_x`.
    pub cyclic_x: bool,
    /// Horizontal periodic domain span when `cyclic_x` is enabled (`> 0`).
    pub period_x: f64,
    /// Whether screen aspect ratio / `cos(lat)` metric adjusts flow directions.
    pub map_direction: bool,
    /// Lower bound on `cos(lat)` in projected tangent velocity scaling (`> 0`).
    pub pole_cos_floor: f64,
    /// Determinant floor for inverting the screen-to-geographic `2x2` Jacobian (`> 0`).
    pub jacobian_det_eps: f64,
    /// Base modulation weight for `Luminance` compositing (`>= 0`).
    pub luminance_base_weight: f64,
    /// Mid-tone emphasis weight for `Luminance` compositing (`>= 0`).
    pub luminance_midtone_weight: f64,
    /// Minimum multiplicative factor floor for `Multiply` compositing (`in [0, 1]`).
    pub multiply_floor: f64,
    /// Multiplicative modulation span for `Multiply` compositing (`>= 0`).
    pub multiply_span: f64,
    /// Maximum Newton iterations for built-in iterative inverse projections (`>= 1`).
    pub newton_max_iter: usize,
    /// Convergence tolerance for built-in iterative inverse projections (`> 0`).
    pub newton_tol: f64,
    /// Polar singularity epsilon for built-in inverse projections (`> 0`).
    pub polar_eps: f64,
    /// Minimum total pixels (`width * height`) before Rayon scanline parallelism activates.
    pub parallel_min_pixels: usize,
    /// Upper bound allowed for either output dimension (`>= 1`).
    pub max_resolution: usize,
}

impl Default for LicConfig {
    fn default() -> Self {
        Self {
            kernel_length: 31,
            step_px: 0.85,
            stagnation_eps: 1e-12,
            contrast_low_pct: 2.0,
            contrast_high_pct: 98.0,
            blend_mode: LicBlendMode::Luminance,
            blend_strength: 0.72,
            seed: 0,
            interpolation: InterpolationMode::Bessel,
            cyclic_x: false,
            period_x: 360.0,
            map_direction: true,
            pole_cos_floor: 1e-3,
            jacobian_det_eps: 1e-12,
            luminance_base_weight: 0.55,
            luminance_midtone_weight: 0.45,
            multiply_floor: 0.35,
            multiply_span: 0.95,
            newton_max_iter: 16,
            newton_tol: 1e-11,
            polar_eps: 1e-12,
            parallel_min_pixels: 16_384,
            max_resolution: 16_384,
        }
    }
}

impl LicConfig {
    /// Validate all LIC parameters before executing kernels.
    pub fn validate(&self) -> Result<(), String> {
        if self.kernel_length < 3 {
            return Err("kernel_length must be >= 3".to_string());
        }
        if !self.step_px.is_finite() || self.step_px <= 0.0 {
            return Err("step_px must be finite and positive".to_string());
        }
        if !self.stagnation_eps.is_finite() || self.stagnation_eps < 0.0 {
            return Err("stagnation_eps must be finite and non-negative".to_string());
        }
        if !self.contrast_low_pct.is_finite()
            || !self.contrast_high_pct.is_finite()
            || !(0.0..100.0).contains(&self.contrast_low_pct)
            || !(0.0..=100.0).contains(&self.contrast_high_pct)
            || self.contrast_high_pct <= self.contrast_low_pct
        {
            return Err(
                "contrast percentiles must be finite with 0 <= low < high <= 100".to_string(),
            );
        }
        if !self.blend_strength.is_finite() || !(0.0..=1.0).contains(&self.blend_strength) {
            return Err("blend_strength must be finite and in [0, 1]".to_string());
        }
        if !self.period_x.is_finite() || self.period_x <= 0.0 {
            return Err("period_x must be finite and positive".to_string());
        }
        if !self.pole_cos_floor.is_finite()
            || !(0.0 < self.pole_cos_floor && self.pole_cos_floor <= 1.0)
        {
            return Err("pole_cos_floor must be finite and in (0, 1]".to_string());
        }
        if !self.jacobian_det_eps.is_finite() || self.jacobian_det_eps <= 0.0 {
            return Err("jacobian_det_eps must be finite and positive".to_string());
        }
        if !self.luminance_base_weight.is_finite() || self.luminance_base_weight < 0.0 {
            return Err("luminance_base_weight must be finite and non-negative".to_string());
        }
        if !self.luminance_midtone_weight.is_finite() || self.luminance_midtone_weight < 0.0 {
            return Err("luminance_midtone_weight must be finite and non-negative".to_string());
        }
        if !self.multiply_floor.is_finite() || !(0.0..=1.0).contains(&self.multiply_floor) {
            return Err("multiply_floor must be finite and in [0, 1]".to_string());
        }
        if !self.multiply_span.is_finite() || self.multiply_span < 0.0 {
            return Err("multiply_span must be finite and non-negative".to_string());
        }
        if self.newton_max_iter < 1 {
            return Err("newton_max_iter must be >= 1".to_string());
        }
        if !self.newton_tol.is_finite() || self.newton_tol <= 0.0 {
            return Err("newton_tol must be finite and positive".to_string());
        }
        if !self.polar_eps.is_finite() || self.polar_eps <= 0.0 {
            return Err("polar_eps must be finite and positive".to_string());
        }
        if self.parallel_min_pixels < 1 {
            return Err("parallel_min_pixels must be >= 1".to_string());
        }
        if self.max_resolution < 1 {
            return Err("max_resolution must be >= 1".to_string());
        }
        Ok(())
    }

    fn to_raster_config(self) -> RasterConfig {
        RasterConfig {
            period_x: self.period_x,
            newton_max_iter: self.newton_max_iter,
            newton_tol: self.newton_tol,
            polar_eps: self.polar_eps,
            parallel_min_pixels: self.parallel_min_pixels,
            ..RasterConfig::default()
        }
    }
}

/// Output buffers produced by [`compute_lic_rectilinear`] and [`compute_lic_projected`].
#[derive(Debug, Clone, PartialEq)]
pub struct LicOutput {
    /// Flat row-major `(height, width)` normalized LIC texture with `f64::NAN` on masked pixels.
    pub lic: Vec<f64>,
    /// Flat row-major `(height, width)` sampled scalar (or speed magnitude) with `f64::NAN` on masks.
    pub scalar: Vec<f64>,
}

fn validate_dims(width: usize, height: usize, cfg: &LicConfig) -> Result<usize, String> {
    if width == 0 || height == 0 {
        return Err("width and height must be positive".to_string());
    }
    if width > cfg.max_resolution || height > cfg.max_resolution {
        return Err(format!(
            "resolution ({width}, {height}) exceeds max_resolution={}",
            cfg.max_resolution
        ));
    }
    width
        .checked_mul(height)
        .ok_or_else(|| "LIC pixel count overflows usize".to_string())
}

fn validate_scalar_slice(scalar: Option<&[f64]>, n_nodes: usize) -> Result<(), String> {
    if let Some(s) = scalar {
        if s.len() != n_nodes {
            return Err("scalar must have shape (ny, nx) matching u and v".to_string());
        }
    }
    Ok(())
}

#[inline]
fn resolve_compc_cell(
    x_coords: &[f64],
    y_coords: &[f64],
    cyclic: &CyclicAxisSpec,
    x: f64,
    y: f64,
) -> Option<(usize, usize, f64, usize, f64)> {
    let (ix, ix_next, sx) = cyclic.resolve_data_x(x_coords, x)?;
    let cy = data_1d_to_compc(y_coords, y)?;
    let iy = (cy.floor() as usize).min(y_coords.len() - 2);
    let sy = (cy - iy as f64).clamp(0.0, 1.0);
    Some((ix, ix_next, sx, iy, sy))
}

#[inline]
fn sample_scalar_bilinear(
    scalar: &[f64],
    nx: usize,
    ix: usize,
    ix_next: usize,
    sx: f64,
    iy: usize,
    sy: f64,
) -> f64 {
    let row0 = iy * nx;
    let row1 = row0 + nx;
    let v00 = scalar[row0 + ix];
    let v01 = scalar[row0 + ix_next];
    let v10 = scalar[row1 + ix];
    let v11 = scalar[row1 + ix_next];
    if !v00.is_finite() || !v01.is_finite() || !v10.is_finite() || !v11.is_finite() {
        return f64::NAN;
    }
    let omsx = 1.0 - sx;
    let omsy = 1.0 - sy;
    omsy * (omsx * v00 + sx * v01) + sy * (omsx * v10 + sx * v11)
}

#[inline]
fn wrap_signed_delta(delta: f64, period: f64) -> f64 {
    let half = 0.5 * period;
    (delta + half).rem_euclid(period) - half
}

/// Compute local finite-difference step `dc` along a 1D pixel axis.
fn axis_derivatives(coords: &[f64]) -> Vec<f64> {
    let n = coords.len();
    let mut deriv = vec![1.0_f64; n];
    if n < 2 {
        return deriv;
    }
    deriv[0] = coords[1] - coords[0];
    for i in 1..(n - 1) {
        deriv[i] = 0.5 * (coords[i + 1] - coords[i - 1]);
    }
    deriv[n - 1] = coords[n - 1] - coords[n - 2];
    deriv
}

/// Compact 16-byte cache-local pixel state for fast parallel RK2 LIC advection.
///
/// `flag`: `0` = masked/`NaN`, `1` = valid stagnant, `2` = valid unit direction `(dx, dy)`.
#[repr(C)]
#[derive(Clone, Copy)]
struct LicPixel {
    dx: f32,
    dy: f32,
    noise: f32,
    flag: u32,
}

/// Integrate one pixel along forward/backward RK2 streamlines with Hann weighting.
#[inline]
fn integrate_lic_pixel(
    col: usize,
    row: usize,
    width: usize,
    height: usize,
    grid: &[LicPixel],
    weights: &[f64],
    step_f32: f32,
) -> f64 {
    let center = grid[row * width + col];
    if center.flag == 0 {
        return f64::NAN;
    }

    let mut acc = center.noise as f64;
    if center.flag == 1 {
        return acc;
    }

    let mut w_sum = 1.0_f64;
    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let half_step = 0.5 * step_f32;
    let w_max = width - 1;
    let h_max = height - 1;
    let col_f = col as f32;
    let row_f = row as f32;

    for sign in [1.0_f32, -1.0_f32] {
        let mut px = col_f;
        let mut py = row_f;
        let s_step = sign * step_f32;
        let s_half = sign * half_step;
        let mut d1x = center.dx;
        let mut d1y = center.dy;
        for &w in weights {
            let mx = px + s_half * d1x;
            let my = py + s_half * d1y;
            if mx < -0.5 || mx > max_x + 0.5 || my < -0.5 || my > max_y + 0.5 {
                break;
            }
            let mix = ((mx + 0.5) as usize).min(w_max);
            let miy = ((my + 0.5) as usize).min(h_max);
            let mid = grid[miy * width + mix];
            if mid.flag != 2 {
                break;
            }
            let d2x = mid.dx;
            let d2y = mid.dy;
            // Guard against 180-degree reversal across tight vortex cores or saddles.
            if d1x * d2x + d1y * d2y < 0.0 {
                break;
            }

            let nx_p = px + s_step * d2x;
            let ny_p = py + s_step * d2y;
            if nx_p < -0.5 || nx_p > max_x + 0.5 || ny_p < -0.5 || ny_p > max_y + 0.5 {
                break;
            }
            let ix = ((nx_p + 0.5) as usize).min(w_max);
            let iy = ((ny_p + 0.5) as usize).min(h_max);
            let next = grid[iy * width + ix];
            if next.flag == 0 {
                break;
            }
            acc += w * (next.noise as f64);
            w_sum += w;
            if next.flag != 2 {
                break;
            }
            px = nx_p;
            py = ny_p;
            d1x = next.dx;
            d1y = next.dy;
        }
    }

    acc / w_sum
}

/// Pack a raw screen-pixel vector and deterministic noise value into a `LicPixel`.
#[inline]
fn pack_pixel_dir(vx: f64, vy: f64, noise: f32, cfg: &LicConfig) -> LicPixel {
    if !vx.is_finite() || !vy.is_finite() {
        return LicPixel {
            dx: 0.0,
            dy: 0.0,
            noise,
            flag: 0,
        };
    }
    let speed = fast_hypot(vx, vy);
    if !speed.is_finite() {
        return LicPixel {
            dx: 0.0,
            dy: 0.0,
            noise,
            flag: 0,
        };
    }
    if speed <= cfg.stagnation_eps {
        LicPixel {
            dx: 0.0,
            dy: 0.0,
            noise,
            flag: 1,
        }
    } else {
        let inv = 1.0 / speed;
        LicPixel {
            dx: (vx * inv) as f32,
            dy: (vy * inv) as f32,
            noise,
            flag: 2,
        }
    }
}

/// Run parallel RK2 LIC advection directly over an already-packed `LicPixel` buffer.
fn run_lic_rk2_grid(grid: &[LicPixel], width: usize, height: usize, cfg: &LicConfig) -> Vec<f64> {
    let total = width * height;
    let half_len = cfg.kernel_length / 2;
    let denom = (half_len + 1) as f64;
    let weights: Vec<f64> = (1..=half_len)
        .map(|k| 0.5 * (1.0 + (PI * (k as f64) / denom).cos()))
        .collect();
    let step_f32 = cfg.step_px as f32;

    let mut lic = vec![f64::NAN; total];
    if total >= cfg.parallel_min_pixels {
        for_each_chunks_mut(&mut lic, width, &|row, dst| {
            for (col, slot) in dst.iter_mut().enumerate() {
                *slot = integrate_lic_pixel(col, row, width, height, grid, &weights, step_f32);
            }
        });
    } else {
        for (row, dst) in lic.chunks_exact_mut(width).enumerate() {
            for (col, slot) in dst.iter_mut().enumerate() {
                *slot = integrate_lic_pixel(col, row, width, height, grid, &weights, step_f32);
            }
        }
    }
    lic
}

fn fill_and_run_lic<F>(
    width: usize,
    height: usize,
    total: usize,
    cfg: &LicConfig,
    fill_row: F,
) -> LicOutput
where
    F: Fn(usize, &mut [LicPixel], &mut [f64]) + Sync,
{
    let mut grid = vec![
        LicPixel {
            dx: 0.0,
            dy: 0.0,
            noise: 0.0,
            flag: 0,
        };
        total
    ];
    let mut scalar_out = vec![f64::NAN; total];

    if total >= cfg.parallel_min_pixels {
        for_each_chunks_mut_2(
            &mut grid,
            width,
            &mut scalar_out,
            width,
            &|row, grid_row, sc_row| {
                fill_row(row, grid_row, sc_row);
            },
        );
    } else {
        for (row, (grid_row, sc_row)) in grid
            .chunks_exact_mut(width)
            .zip(scalar_out.chunks_exact_mut(width))
            .enumerate()
        {
            fill_row(row, grid_row, sc_row);
        }
    }

    let lic = run_lic_rk2_grid(&grid, width, height, cfg);
    LicOutput {
        lic,
        scalar: scalar_out,
    }
}

/// Compute screen-space LIC and scalar arrays on a rectilinear or log/inverted axis grid.
#[expect(
    clippy::too_many_arguments,
    reason = "public rectilinear LIC API exposes flat grid, vector, and kernel parameters for FFI callers"
)]
pub fn compute_lic_rectilinear(
    x_coords: &[f64],
    y_coords: &[f64],
    u: &[f64],
    v: &[f64],
    scalar: Option<&[f64]>,
    x_pixel_coords: &[f64],
    y_pixel_coords: &[f64],
    cfg: &LicConfig,
) -> Result<LicOutput, String> {
    cfg.validate()?;
    validate_strictly_increasing(x_coords, "x_coords").map_err(|e| e.message)?;
    validate_strictly_increasing(y_coords, "y_coords").map_err(|e| e.message)?;
    let width = x_pixel_coords.len();
    let height = y_pixel_coords.len();
    let total = validate_dims(width, height, cfg)?;

    let nx = x_coords.len();
    let ny = y_coords.len();
    validate_scalar_slice(scalar, nx * ny)?;
    let cyclic =
        CyclicAxisSpec::from_coords(x_coords, cfg.cyclic_x, cfg.period_x).map_err(|e| e.message)?;
    let (field, domain_max) =
        VectorField2D::from_rectilinear(u, v, nx, ny, cyclic).map_err(|e| e.message)?;

    let dx_px = axis_derivatives(x_pixel_coords);
    let dy_px = axis_derivatives(y_pixel_coords);

    let x_cells: Vec<Option<(usize, usize, f64)>> = x_pixel_coords
        .iter()
        .map(|&x| cyclic.resolve_data_x(x_coords, x))
        .collect();
    let y_cells: Vec<Option<(usize, f64)>> = y_pixel_coords
        .iter()
        .map(|&y| {
            let cy = data_1d_to_compc(y_coords, y)?;
            let iy = (cy.floor() as usize).min(ny - 2);
            Some((iy, (cy - iy as f64).clamp(0.0, 1.0)))
        })
        .collect();

    let fill_row = |row: usize, grid_row: &mut [LicPixel], sc_row: &mut [f64]| {
        let Some((iy, sy)) = y_cells[row] else {
            return;
        };
        let dy_step = dy_px[row];
        let dy_ok = dy_step.is_finite() && dy_step != 0.0;
        let inv_dy = if !dy_ok {
            0.0
        } else if cfg.map_direction {
            1.0 / dy_step
        } else {
            dy_step.signum()
        };
        let mut state = cfg.seed ^ (row as u64).wrapping_mul(ROW_SEED_MIX);
        for col in 0..width {
            let noise = splitmix64_f64(&mut state) as f32;
            let Some((ix, ix_next, sx)) = x_cells[col] else {
                continue;
            };
            let Some(sample) =
                field.interp_norm_and_raw_cell(ix, ix_next, sx, iy, sy, cfg.interpolation)
            else {
                continue;
            };
            let dx_step = dx_px[col];
            if !dy_ok || !dx_step.is_finite() || dx_step == 0.0 {
                continue;
            }
            let inv_dx = if cfg.map_direction {
                1.0 / dx_step
            } else {
                dx_step.signum()
            };
            grid_row[col] = pack_pixel_dir(
                sample.u_scaled * inv_dx,
                sample.v_scaled * inv_dy,
                noise,
                cfg,
            );
            sc_row[col] = match scalar {
                Some(s) => sample_scalar_bilinear(s, nx, ix, ix_next, sx, iy, sy),
                None => fast_hypot(sample.u_scaled, sample.v_scaled) * domain_max,
            };
        }
    };

    Ok(fill_and_run_lic(width, height, total, cfg, fill_row))
}

#[inline]
fn diff_lon_lat(
    lon_grid: &[f64],
    lat_grid: &[f64],
    idx_lo: usize,
    idx_hi: usize,
    step_span: f64,
    period_x: f64,
) -> Option<(f64, f64)> {
    let lo_lon = lon_grid[idx_lo];
    let hi_lon = lon_grid[idx_hi];
    let lo_lat = lat_grid[idx_lo];
    let hi_lat = lat_grid[idx_hi];
    if !lo_lon.is_finite() || !hi_lon.is_finite() || !lo_lat.is_finite() || !hi_lat.is_finite() {
        return None;
    }
    let dlon = wrap_signed_delta(hi_lon - lo_lon, period_x) / step_span;
    let dlat = (hi_lat - lo_lat) / step_span;
    Some((dlon, dlat))
}

#[inline]
fn local_axis_jacobian(
    lon_grid: &[f64],
    lat_grid: &[f64],
    center: usize,
    prev: Option<usize>,
    next: Option<usize>,
    period_x: f64,
) -> Option<(f64, f64)> {
    if let (Some(lo), Some(hi)) = (prev, next) {
        if let Some(d) = diff_lon_lat(lon_grid, lat_grid, lo, hi, 2.0, period_x) {
            return Some(d);
        }
    }
    if let Some(hi) = next {
        if let Some(d) = diff_lon_lat(lon_grid, lat_grid, center, hi, 1.0, period_x) {
            return Some(d);
        }
    }
    if let Some(lo) = prev {
        if let Some(d) = diff_lon_lat(lon_grid, lat_grid, lo, center, 1.0, period_x) {
            return Some(d);
        }
    }
    None
}

/// Compute screen-space LIC and scalar arrays on projected `GeoAxes` coordinates
/// using either a built-in inverse projection or precomputed `(lon_grid, lat_grid)`.
#[expect(
    clippy::too_many_arguments,
    reason = "public projected LIC API exposes flat grid, projection, and kernel parameters for FFI callers"
)]
pub fn compute_lic_projected(
    lon_coords: &[f64],
    lat_coords: &[f64],
    u: &[f64],
    v: &[f64],
    scalar: Option<&[f64]>,
    width: usize,
    height: usize,
    proj: Option<&BuiltinProjection>,
    extent: Option<[f64; 4]>,
    lon_grid_opt: Option<&[f64]>,
    lat_grid_opt: Option<&[f64]>,
    cfg: &LicConfig,
) -> Result<LicOutput, String> {
    cfg.validate()?;
    validate_strictly_increasing(lon_coords, "lon_coords").map_err(|e| e.message)?;
    validate_strictly_increasing(lat_coords, "lat_coords").map_err(|e| e.message)?;
    let total = validate_dims(width, height, cfg)?;

    let nx = lon_coords.len();
    let ny = lat_coords.len();
    validate_scalar_slice(scalar, nx * ny)?;
    let cyclic = CyclicAxisSpec::from_coords(lon_coords, cfg.cyclic_x, cfg.period_x)
        .map_err(|e| e.message)?;
    let (field, domain_max) =
        VectorField2D::from_rectilinear(u, v, nx, ny, cyclic).map_err(|e| e.message)?;

    let owned_lon: Vec<f64>;
    let owned_lat: Vec<f64>;
    let (lon_grid, lat_grid): (&[f64], &[f64]) = match (lon_grid_opt, lat_grid_opt) {
        (Some(lg), Some(ltg)) => {
            if lg.len() != total || ltg.len() != total {
                return Err("lon_grid and lat_grid must have shape (height, width)".to_string());
            }
            (lg, ltg)
        }
        (None, None) => {
            let p = proj.ok_or_else(|| {
                "either (proj, extent) or (lon_grid, lat_grid) must be provided".to_string()
            })?;
            let ext = extent.ok_or_else(|| "extent is required with proj".to_string())?;
            if ext.iter().any(|v| !v.is_finite()) {
                return Err("extent values must be finite".to_string());
            }
            let rcfg = cfg.to_raster_config();
            let dx = (ext[2] - ext[0]) / (width as f64);
            let dy = (ext[3] - ext[1]) / (height as f64);
            let mut lbuf = vec![f64::NAN; total];
            let mut tbuf = vec![f64::NAN; total];
            if total >= cfg.parallel_min_pixels {
                for_each_chunks_mut_2(&mut lbuf, width, &mut tbuf, width, &|row, lr, tr| {
                    let py = ext[1] + ((row as f64) + 0.5) * dy;
                    for col in 0..width {
                        let px = ext[0] + ((col as f64) + 0.5) * dx;
                        if let Some((lon_v, lat_v)) = p.inverse(px, py, &rcfg) {
                            lr[col] = lon_v;
                            tr[col] = lat_v;
                        }
                    }
                });
            } else {
                for (row, (lr, tr)) in lbuf
                    .chunks_exact_mut(width)
                    .zip(tbuf.chunks_exact_mut(width))
                    .enumerate()
                {
                    let py = ext[1] + ((row as f64) + 0.5) * dy;
                    for col in 0..width {
                        let px = ext[0] + ((col as f64) + 0.5) * dx;
                        if let Some((lon_v, lat_v)) = p.inverse(px, py, &rcfg) {
                            lr[col] = lon_v;
                            tr[col] = lat_v;
                        }
                    }
                }
            }
            owned_lon = lbuf;
            owned_lat = tbuf;
            (&owned_lon, &owned_lat)
        }
        _ => return Err("lon_grid and lat_grid must both be provided or both omitted".to_string()),
    };

    let fill_row = |row: usize, grid_row: &mut [LicPixel], sc_row: &mut [f64]| {
        let row_base = row * width;
        let row_prev = row.checked_sub(1).map(|r| r * width);
        let row_next = if row + 1 < height {
            Some((row + 1) * width)
        } else {
            None
        };
        let mut state = cfg.seed ^ (row as u64).wrapping_mul(ROW_SEED_MIX);
        for col in 0..width {
            let noise = splitmix64_f64(&mut state) as f32;
            let center = row_base + col;
            let lon_v = lon_grid[center];
            let lat_v = lat_grid[center];
            if !lon_v.is_finite() || !lat_v.is_finite() {
                continue;
            }
            let Some((ix, ix_next, sx, iy, sy)) =
                resolve_compc_cell(lon_coords, lat_coords, &cyclic, lon_v, lat_v)
            else {
                continue;
            };
            let Some(sample) =
                field.interp_norm_and_raw_cell(ix, ix_next, sx, iy, sy, cfg.interpolation)
            else {
                continue;
            };

            sc_row[col] = match scalar {
                Some(s) => sample_scalar_bilinear(s, nx, ix, ix_next, sx, iy, sy),
                None => fast_hypot(sample.u_scaled, sample.v_scaled) * domain_max,
            };

            let prev_c = col.checked_sub(1).map(|c| row_base + c);
            let next_c = if col + 1 < width {
                Some(row_base + col + 1)
            } else {
                None
            };
            let prev_r = row_prev.map(|rb| rb + col);
            let next_r = row_next.map(|rb| rb + col);

            let (Some((dlon_dc, dlat_dc)), Some((dlon_dr, dlat_dr))) = (
                local_axis_jacobian(lon_grid, lat_grid, center, prev_c, next_c, cfg.period_x),
                local_axis_jacobian(lon_grid, lat_grid, center, prev_r, next_r, cfg.period_x),
            ) else {
                grid_row[col] = LicPixel {
                    dx: 0.0,
                    dy: 0.0,
                    noise,
                    flag: 1,
                };
                continue;
            };
            let det = dlon_dc * dlat_dr - dlon_dr * dlat_dc;
            if !det.is_finite() || det.abs() <= cfg.jacobian_det_eps {
                grid_row[col] = LicPixel {
                    dx: 0.0,
                    dy: 0.0,
                    noise,
                    flag: 1,
                };
                continue;
            }
            let cos_lat = if cfg.map_direction {
                lat_v.to_radians().cos().abs().max(cfg.pole_cos_floor)
            } else {
                1.0
            };
            let u_deg = sample.u_scaled / cos_lat;
            let v_deg = sample.v_scaled;
            let inv_det = 1.0 / det;
            let vx_px = (dlat_dr * u_deg - dlon_dr * v_deg) * inv_det;
            let vy_px = (-dlat_dc * u_deg + dlon_dc * v_deg) * inv_det;
            grid_row[col] = pack_pixel_dir(vx_px, vy_px, noise, cfg);
        }
    };

    Ok(fill_and_run_lic(width, height, total, cfg, fill_row))
}

/// Compute linear-time percentile bounds `[lo, hi]` across finite values.
fn finite_percentile_bounds(values: &[f64], low_pct: f64, high_pct: f64) -> (f64, f64) {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return (0.0, 1.0);
    }
    let last = finite.len() - 1;
    let lo_idx = ((low_pct / 100.0) * (last as f64)).round() as usize;
    let hi_idx = ((high_pct / 100.0) * (last as f64)).round() as usize;
    let lo_pos = lo_idx.min(last);
    let hi_pos = hi_idx.max(lo_pos).min(last);
    let (_, lo_val, _) = finite.select_nth_unstable_by(lo_pos, f64::total_cmp);
    let lo = *lo_val;
    let (_, hi_val, _) = finite.select_nth_unstable_by(hi_pos, f64::total_cmp);
    let hi = *hi_val;
    if hi <= lo {
        (lo, lo + 1.0)
    } else {
        (lo, hi)
    }
}

#[inline]
fn soft_light_channel(base: f64, blend: f64) -> f64 {
    if blend <= 0.5 {
        base - (1.0 - 2.0 * blend) * base * (1.0 - base)
    } else {
        let d = if base <= 0.25 {
            ((16.0 * base - 12.0) * base + 4.0) * base
        } else {
            base.sqrt()
        };
        base + (2.0 * blend - 1.0) * (d - base)
    }
}

#[inline]
fn apply_blend_channel(base_u8: u8, tex: f64, cfg: &LicConfig) -> u8 {
    let base = (base_u8 as f64) / 255.0;
    let strength = cfg.blend_strength;
    let blended = match cfg.blend_mode {
        LicBlendMode::Luminance => {
            // Centered lift/darken preserves hue readability across light and dark colormaps.
            let delta = (tex - 0.5) * strength;
            let weight = cfg.luminance_base_weight
                + cfg.luminance_midtone_weight * (1.0 - (2.0 * base - 1.0).abs());
            (base + delta * weight).clamp(0.0, 1.0)
        }
        LicBlendMode::SoftLight => {
            let sl = soft_light_channel(base, tex);
            base + strength * (sl - base)
        }
        LicBlendMode::Multiply => {
            let factor =
                (1.0 - strength) + strength * (cfg.multiply_floor + cfg.multiply_span * tex);
            (base * factor).clamp(0.0, 1.0)
        }
    };
    (blended * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Composite LIC texture and optional scalar color-mapping into packed RGBA bytes `[H * W * 4]`.
pub fn blend_lic_rgba(
    lic: &[f64],
    scalar: Option<&[f64]>,
    vmin: f64,
    vmax: f64,
    lut: Option<&[u8]>,
    alpha: f64,
    cfg: &LicConfig,
) -> Result<Vec<u8>, String> {
    cfg.validate()?;
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err("alpha must be finite and in [0, 1]".to_string());
    }
    let n_pix = lic.len();
    if let Some(s) = scalar {
        if s.len() != n_pix {
            return Err("scalar must match lic length".to_string());
        }
    }
    let use_color = match (scalar, lut) {
        (Some(_), Some(l)) => {
            if l.len() < 4 || l.len() % 4 != 0 {
                return Err(
                    "lut must be a contiguous RGBA array with length multiple of 4".to_string(),
                );
            }
            if !vmin.is_finite() || !vmax.is_finite() || vmax < vmin {
                return Err("vmin and vmax must be finite with vmax >= vmin".to_string());
            }
            true
        }
        (None, None) | (None, Some(_)) | (Some(_), None) => false,
    };

    let (lo, hi) = finite_percentile_bounds(lic, cfg.contrast_low_pct, cfg.contrast_high_pct);
    let inv_stretch = 1.0 / (hi - lo);
    let span = vmax - vmin;
    let inv_span = if span > 0.0 { 1.0 / span } else { 0.0 };
    let alpha_u8 = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;

    let mut out = vec![0u8; n_pix * 4];
    let write_pixel = |i: usize, dst: &mut [u8]| {
        let lv = lic[i];
        if !lv.is_finite() {
            return;
        }
        let tex = ((lv - lo) * inv_stretch).clamp(0.0, 1.0);
        if use_color {
            if let (Some(sc), Some(l)) = (scalar, lut) {
                let sv = sc[i];
                if !sv.is_finite() {
                    return;
                }
                let rgba = map_scalar_to_rgba_lut(sv, vmin, inv_span, l, alpha);
                dst[0] = apply_blend_channel(rgba[0], tex, cfg);
                dst[1] = apply_blend_channel(rgba[1], tex, cfg);
                dst[2] = apply_blend_channel(rgba[2], tex, cfg);
                dst[3] = rgba[3];
            }
        } else {
            let g = (tex * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[0] = g;
            dst[1] = g;
            dst[2] = g;
            dst[3] = alpha_u8;
        }
    };

    if n_pix >= cfg.parallel_min_pixels {
        const PIXEL_CHUNK: usize = 256;
        for_each_chunks_mut(&mut out, PIXEL_CHUNK * 4, &|chunk_idx, dst_chunk| {
            let start = chunk_idx * PIXEL_CHUNK;
            for (offset, dst) in dst_chunk.chunks_exact_mut(4).enumerate() {
                write_pixel(start + offset, dst);
            }
        });
    } else {
        for (i, dst) in out.chunks_exact_mut(4).enumerate() {
            write_pixel(i, dst);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
        if n <= 1 {
            return vec![start];
        }
        (0..n)
            .map(|i| start + (stop - start) * (i as f64) / ((n - 1) as f64))
            .collect()
    }

    #[test]
    fn test_lic_config_validation() {
        assert!(LicConfig::default().validate().is_ok());
        assert!(LicConfig {
            kernel_length: 2,
            ..LicConfig::default()
        }
        .validate()
        .is_err());
        assert!(LicConfig {
            step_px: 0.0,
            ..LicConfig::default()
        }
        .validate()
        .is_err());
        assert!(LicConfig {
            contrast_low_pct: 90.0,
            contrast_high_pct: 80.0,
            ..LicConfig::default()
        }
        .validate()
        .is_err());
        assert!(LicConfig {
            blend_strength: 1.5,
            ..LicConfig::default()
        }
        .validate()
        .is_err());
        assert!(LicBlendMode::parse("invalid").is_err());
    }

    #[test]
    fn test_lic_rectilinear_determinism_mask_and_stagnation() {
        let x = linspace(0.0, 10.0, 21);
        let y = linspace(0.0, 10.0, 21);
        let mut u = vec![1.0_f64; 21 * 21];
        let mut v = vec![0.0_f64; 21 * 21];
        // Punch a NaN obstacle block in the interior.
        for iy in 9..=11 {
            for ix in 9..=11 {
                u[iy * 21 + ix] = f64::NAN;
                v[iy * 21 + ix] = f64::NAN;
            }
        }
        // Zero-wind node at bottom-left corner stays finite/opaque.
        u[0] = 0.0;
        let xp = linspace(0.0, 10.0, 48);
        let yp = linspace(0.0, 10.0, 48);
        let cfg = LicConfig {
            seed: 42,
            kernel_length: 15,
            ..LicConfig::default()
        };
        let out1 = compute_lic_rectilinear(&x, &y, &u, &v, None, &xp, &yp, &cfg).expect("lic1");
        let out2 = compute_lic_rectilinear(&x, &y, &u, &v, None, &xp, &yp, &cfg).expect("lic2");
        for (a, b) in out1.lic.iter().zip(out2.lic.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        // Center pixel inside NaN block is strictly NaN.
        assert!(out1.lic[24 * 48 + 24].is_nan());
        // Corner stagnant zero-wind pixel remains finite.
        assert!(out1.lic[0].is_finite());

        // Blend across all 3 modes plus grayscale.
        let lut = [0u8, 60, 200, 255, 220, 40, 20, 255];
        for mode in [
            LicBlendMode::Luminance,
            LicBlendMode::SoftLight,
            LicBlendMode::Multiply,
        ] {
            let bcfg = LicConfig {
                blend_mode: mode,
                ..cfg
            };
            let rgba = blend_lic_rgba(
                &out1.lic,
                Some(&out1.scalar),
                0.0,
                1.0,
                Some(&lut),
                0.9,
                &bcfg,
            )
            .expect("blend");
            assert_eq!(rgba[(24 * 48 + 24) * 4 + 3], 0);
            assert!(rgba[3] > 0);
        }
        let gray = blend_lic_rgba(&out1.lic, None, 0.0, 1.0, None, 0.8, &cfg).expect("gray");
        assert_eq!(gray[(24 * 48 + 24) * 4 + 3], 0);
        assert!(gray[3] > 0);
    }

    #[test]
    fn test_lic_cyclic_wrap_and_projected_robinson_polar() {
        let lon = linspace(0.0, 355.0, 72);
        let lat = linspace(-80.0, 80.0, 33);
        let mut u = vec![0.0_f64; 72 * 33];
        let mut v = vec![0.0_f64; 72 * 33];
        for (iy, &lv) in lat.iter().enumerate() {
            for (ix, &xv) in lon.iter().enumerate() {
                let k = iy * 72 + ix;
                u[k] = lv.to_radians().cos() * 10.0;
                v[k] = (2.0 * xv.to_radians()).sin() * 2.0;
            }
        }
        let cfg = LicConfig {
            cyclic_x: true,
            period_x: 360.0,
            kernel_length: 19,
            ..LicConfig::default()
        };
        let robin = BuiltinProjection::from_name("robinson", &[0.0, 6371000.0, 0.0, 0.0])
            .expect("robinson");
        let out_r = compute_lic_projected(
            &lon,
            &lat,
            &u,
            &v,
            None,
            80,
            40,
            Some(&robin),
            Some([-1.7e7, -8.6e6, 1.7e7, 8.6e6]),
            None,
            None,
            &cfg,
        )
        .expect("lic robin");
        // Exterior corner outside Robinson globe is NaN.
        assert!(out_r.lic[0].is_nan());
        // Interior equatorial center is finite.
        assert!(out_r.lic[20 * 80 + 40].is_finite());

        // PlateCarree(180) wraps seamlessly across prime/antimeridian.
        let pc = BuiltinProjection::from_name("plate_carree", &[180.0]).expect("pc180");
        let out_p = compute_lic_projected(
            &lon,
            &lat,
            &u,
            &v,
            None,
            90,
            45,
            Some(&pc),
            Some([-180.0, -70.0, 180.0, 70.0]),
            None,
            None,
            &cfg,
        )
        .expect("lic pc180");
        assert!(out_p.lic[22 * 90 + 45].is_finite());
        assert!(out_p.lic[22 * 90].is_finite());
    }
}
