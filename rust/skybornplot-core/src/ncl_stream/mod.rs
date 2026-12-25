//! Pure-Rust NCL-faithful streamline tracing, irregular rectilinear grid mapping,
//! Bessel/bilinear vector interpolation, and arrowhead geometry kernels.

use std::f64::consts::FRAC_PI_2;
use std::fmt;

pub mod grid;
pub mod interp;
pub mod trace;

#[cfg(test)]
mod tests;

pub use grid::{
    compute_rectilinear_display_cell_valid, compute_rectilinear_display_cell_valid_with_config,
    expected_cell_nx, sample_rectilinear_field_array, SeamDetectionConfig,
};
pub use trace::{build_streamline_arrow_geometry, trace_ncl_streamlines};

/// Error returned when an `ncl_stream` kernel receives invalid array dimensions or parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NclStreamError {
    /// Human-readable description of the validation error.
    pub message: String,
}

impl NclStreamError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for NclStreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for NclStreamError {}

impl From<&str> for NclStreamError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

impl From<String> for NclStreamError {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

/// Interpolation scheme used for vector sampling during streamline integration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterpolationMode {
    /// NCAR/NCL 16-point Bessel (`FBESL`) / 12-point / 9-point (`FQUAD`) with bilinear (`FDLI`) fallback.
    Bessel,
    /// Pure 4-point bilinear (`FDLI`) interpolation.
    Linear,
}

impl InterpolationMode {
    /// Parse an interpolation mode string (`"bessel"` or `"linear"`).
    pub fn parse(value: &str) -> Result<Self, NclStreamError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "bessel" => Ok(Self::Bessel),
            "linear" | "bilinear" => Ok(Self::Linear),
            _ => Err(NclStreamError::new(format!(
                "{value:?} is not a valid interpolation mode; supported values are 'bessel', 'linear'"
            ))),
        }
    }
}

/// Streamline integration direction relative to each seed point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrationDirection {
    /// Integrate both downstream (`+1`) and upstream (`-1`) and splice into one polyline.
    Both,
    /// Integrate downstream (`+1`) only.
    Forward,
    /// Integrate upstream (`-1`) only, reversed into upstream-to-downstream flow order.
    Backward,
}

impl IntegrationDirection {
    /// Parse an integration direction string (`"both"`, `"forward"`, or `"backward"`).
    pub fn parse(value: &str) -> Result<Self, NclStreamError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "both" => Ok(Self::Both),
            "forward" => Ok(Self::Forward),
            "backward" => Ok(Self::Backward),
            _ => Err(NclStreamError::new(format!(
                "{value:?} is not a valid integration_direction; supported values are 'both', 'forward', 'backward'"
            ))),
        }
    }
}

/// Arrowhead geometry style supported by [`build_streamline_arrow_geometry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamArrowStyle {
    /// 3-vertex open-V `[left_wing, tip, right_wing]`.
    Open,
    /// 3-vertex closed triangle `[tip, left_wing, right_wing]`.
    Filled,
    /// 4-vertex swept chevron `[tip, left_wing, notch, right_wing]`.
    Swept,
}

impl StreamArrowStyle {
    /// Parse an arrowhead style string (`"->"`, `"-|>"`, or `"swept"`).
    pub fn parse(value: &str) -> Result<Self, NclStreamError> {
        match value.trim() {
            "->" => Ok(Self::Open),
            "-|>" => Ok(Self::Filled),
            "swept" => Ok(Self::Swept),
            _ => Err(NclStreamError::new(format!(
                "{value:?} is not a valid arrowstyle; supported values are '->', '-|>', 'swept'"
            ))),
        }
    }

    /// Number of vertices emitted per arrowhead.
    #[inline]
    pub const fn vertices_per_arrow(self) -> usize {
        match self {
            Self::Open | Self::Filled => 3,
            Self::Swept => 4,
        }
    }
}

/// Validated configuration controlling NCL-faithful streamline tracing and arrowhead placement.
///
/// Every tunable threshold and stopping criterion is exposed explicitly on this struct with
/// NCAR/NCL defaults rather than hidden internal magic constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamlineConfig {
    /// Display-space integration step length in pixels (`> 0`).
    pub step_px: f64,
    /// Minimum display-space clearance between neighboring streamlines in pixels (`>= 0`).
    pub min_line_spacing_px: f64,
    /// Minimum display-space seed separation in pixels (`> 0` enables spatial-hash thinning).
    pub min_distance_px: f64,
    /// Minimum display arc-length spacing between arrowheads along a streamline in pixels (`<= 0` uses box-stride mode).
    pub min_arrow_spacing_px: f64,
    /// Nominal arrowhead barb length in display pixels (`>= 0`).
    pub arrow_length_px: f64,
    /// Arrowhead half-angle in radians (`0 < angle < pi/2`).
    pub arrow_half_angle_rad: f64,
    /// Grid-box stride for automatic seeding when `min_distance_px <= 0` (`>= 1`).
    pub line_start_stride: usize,
    /// Grid-box transition stride for arrowhead placement when `min_arrow_spacing_px <= 0` (`>= 1`).
    pub arrow_stride: usize,
    /// Minimum chord displacement factor (`min_step_factor * step_px`) required over `length_check_count` steps.
    pub min_step_factor: f64,
    /// Number of integration steps between progress checks (`>= 1`).
    pub length_check_count: usize,
    /// Step cadence for proximity crossover checks (`< 0` checks on new grid-box entry as in `stdraw.f` `ICKX`,
    /// `0` disables, `> 0` checks on new grid-box entry and every `N` steps without skipping intermediate segments).
    pub crossover_check_count: isize,
    /// Number of recent grid-box transitions excluded from self-crossover collision.
    pub self_exclusion_boxes: usize,
    /// Arc-length self-exclusion multiplier (`self_exclusion_arc_factor * min_line_spacing_px`) preventing
    /// fine-grid premature self-collision.
    pub self_exclusion_arc_factor: f64,
    /// Vector field interpolation scheme (`"bessel"` or `"linear"`).
    pub interpolation: InterpolationMode,
    /// Whether to transform data-space vectors through local display Jacobian `J_data`.
    pub map_direction: bool,
    /// Whether to apply `1 / cos(lat)` zonal scaling when `map_direction` is true.
    pub geographic_cos_lat: bool,
    /// Whether the horizontal x-axis wraps periodically.
    pub cyclic_x: bool,
    /// Period of the horizontal x-axis when `cyclic_x` is true.
    pub period_x: f64,
    /// Optional minimum vector magnitude threshold (`None` disables).
    pub min_magnitude: Option<f64>,
    /// Optional maximum vector magnitude threshold (`None` disables).
    pub max_magnitude: Option<f64>,
    /// Integration direction relative to seed points.
    pub integration_direction: IntegrationDirection,
    /// Polar latitude stop limit in degrees when `geographic_cos_lat` is true.
    pub polar_lat_limit_deg: f64,
    /// Minimum display separation multiplier (`seed_spacing_factor * min_line_spacing_px`) required
    /// around existing curves before accepting an automatic grid seed (`>= 1.0`).
    pub seed_spacing_factor: f64,
    /// Minimum polyline display arc length (`min_curve_length_factor * min_line_spacing_px`) required
    /// to retain an auto-seeded streamline (`>= 0.0`), preventing short bend stubs.
    pub min_curve_length_factor: f64,
    /// Minimum display-space cross-line separation multiplier (`arrow_cross_sep_factor * arrow_length_px`)
    /// between arrowheads on distinct streamlines in stride mode (`>= 0.0`).
    pub arrow_cross_sep_factor: f64,
    /// Minimum display separation factor (`min_arrow_sep_factor * arrow_length_px`) in stride arrow mode.
    pub min_arrow_sep_factor: f64,
    /// Minimum normalized interpolated `duv = du^2 + dv^2` slowdown floor before stopping.
    pub min_duv_cutoff: f64,
    /// Maximum integration steps permitted per half-trace branch.
    pub max_steps_per_direction: usize,
    /// Maximum damped 2D Newton iterations in `display_to_compc`.
    pub inverse_max_iters: usize,
    /// Maximum binary-search iterations for boundary clipping (`<= 24`).
    pub boundary_bisect_iters: usize,
    /// Maximum single-step display jump multiplier (`step_len * max_step_jump_mult + 1.0`) for seam guarding.
    pub max_step_jump_mult: f64,
    /// Segment spatial-hash sub-sampling ratio relative to `min_line_spacing_px`.
    pub subsample_ratio: f64,
    /// Loose squared-residual acceptance tolerance (px^2) when Newton hits `inverse_max_iters`.
    pub newton_residual_sq_loose: f64,
    /// Maximum per-iteration Newton step in computational cell coordinates.
    pub newton_max_cell_step: f64,
    /// Chevron tail notch fraction along the shaft for `"swept"` arrowheads.
    pub swept_notch_ratio: f64,
}

impl Default for StreamlineConfig {
    fn default() -> Self {
        Self {
            step_px: 2.0,
            min_line_spacing_px: 12.0,
            min_distance_px: 0.0,
            min_arrow_spacing_px: 0.0,
            arrow_length_px: 8.0,
            arrow_half_angle_rad: 0.5,
            line_start_stride: 2,
            arrow_stride: 2,
            min_step_factor: 2.0,
            length_check_count: 35,
            crossover_check_count: -99,
            self_exclusion_boxes: 5,
            self_exclusion_arc_factor: 2.5,
            interpolation: InterpolationMode::Bessel,
            map_direction: true,
            geographic_cos_lat: false,
            cyclic_x: false,
            period_x: 360.0,
            min_magnitude: None,
            max_magnitude: None,
            integration_direction: IntegrationDirection::Both,
            polar_lat_limit_deg: 89.9,
            seed_spacing_factor: 2.0,
            min_curve_length_factor: 2.0,
            arrow_cross_sep_factor: 2.4,
            min_arrow_sep_factor: 5.0,
            min_duv_cutoff: 1e-12,
            max_steps_per_direction: 4096,
            inverse_max_iters: 12,
            boundary_bisect_iters: 24,
            max_step_jump_mult: 3.0,
            subsample_ratio: 0.45,
            newton_residual_sq_loose: 1e-6,
            newton_max_cell_step: 1.5,
            swept_notch_ratio: 0.6,
        }
    }
}

impl StreamlineConfig {
    /// Validate all configuration thresholds and bounds.
    pub fn validate(&self) -> Result<(), NclStreamError> {
        if !self.step_px.is_finite() || self.step_px <= 0.0 {
            return Err(NclStreamError::new("step_px must be finite and positive"));
        }
        if !self.min_line_spacing_px.is_finite() || self.min_line_spacing_px < 0.0 {
            return Err(NclStreamError::new(
                "min_line_spacing_px must be finite and non-negative",
            ));
        }
        if !self.min_distance_px.is_finite() || self.min_distance_px < 0.0 {
            return Err(NclStreamError::new(
                "min_distance_px must be finite and non-negative",
            ));
        }
        if !self.min_arrow_spacing_px.is_finite() || self.min_arrow_spacing_px < 0.0 {
            return Err(NclStreamError::new(
                "min_arrow_spacing_px must be finite and non-negative",
            ));
        }
        if !self.arrow_length_px.is_finite() || self.arrow_length_px < 0.0 {
            return Err(NclStreamError::new(
                "arrow_length_px must be finite and non-negative",
            ));
        }
        if !self.arrow_half_angle_rad.is_finite()
            || self.arrow_half_angle_rad <= 0.0
            || self.arrow_half_angle_rad >= FRAC_PI_2
        {
            return Err(NclStreamError::new(
                "arrow_half_angle_rad must be finite and in (0, pi/2)",
            ));
        }
        if self.line_start_stride < 1 {
            return Err(NclStreamError::new("line_start_stride must be >= 1"));
        }
        if self.arrow_stride < 1 {
            return Err(NclStreamError::new("arrow_stride must be >= 1"));
        }
        if !self.min_step_factor.is_finite() || self.min_step_factor < 0.0 {
            return Err(NclStreamError::new(
                "min_step_factor must be finite and non-negative",
            ));
        }
        if self.length_check_count < 1 {
            return Err(NclStreamError::new("length_check_count must be >= 1"));
        }
        if !self.self_exclusion_arc_factor.is_finite() || self.self_exclusion_arc_factor < 0.0 {
            return Err(NclStreamError::new(
                "self_exclusion_arc_factor must be finite and non-negative",
            ));
        }
        if self.cyclic_x && (!self.period_x.is_finite() || self.period_x <= 0.0) {
            return Err(NclStreamError::new(
                "period_x must be finite and positive when cyclic_x is true",
            ));
        }
        if let Some(min_mag) = self.min_magnitude {
            if !min_mag.is_finite() || min_mag < 0.0 {
                return Err(NclStreamError::new(
                    "min_magnitude must be finite and non-negative",
                ));
            }
        }
        if let Some(max_mag) = self.max_magnitude {
            if !max_mag.is_finite() || max_mag <= 0.0 {
                return Err(NclStreamError::new(
                    "max_magnitude must be finite and positive",
                ));
            }
        }
        if let (Some(min_mag), Some(max_mag)) = (self.min_magnitude, self.max_magnitude) {
            if max_mag < min_mag {
                return Err(NclStreamError::new(
                    "max_magnitude must be >= min_magnitude",
                ));
            }
        }
        if !self.polar_lat_limit_deg.is_finite()
            || self.polar_lat_limit_deg <= 0.0
            || self.polar_lat_limit_deg > 90.0
        {
            return Err(NclStreamError::new(
                "polar_lat_limit_deg must be finite and in (0, 90]",
            ));
        }
        if !self.seed_spacing_factor.is_finite() || self.seed_spacing_factor < 1.0 {
            return Err(NclStreamError::new(
                "seed_spacing_factor must be finite and >= 1.0",
            ));
        }
        if !self.min_curve_length_factor.is_finite() || self.min_curve_length_factor < 0.0 {
            return Err(NclStreamError::new(
                "min_curve_length_factor must be finite and >= 0.0",
            ));
        }
        if !self.arrow_cross_sep_factor.is_finite() || self.arrow_cross_sep_factor < 0.0 {
            return Err(NclStreamError::new(
                "arrow_cross_sep_factor must be finite and >= 0.0",
            ));
        }
        if !self.min_arrow_sep_factor.is_finite() || self.min_arrow_sep_factor < 0.0 {
            return Err(NclStreamError::new(
                "min_arrow_sep_factor must be finite and non-negative",
            ));
        }
        if !self.min_duv_cutoff.is_finite() || self.min_duv_cutoff < 0.0 {
            return Err(NclStreamError::new(
                "min_duv_cutoff must be finite and non-negative",
            ));
        }
        if self.max_steps_per_direction < 1 {
            return Err(NclStreamError::new("max_steps_per_direction must be >= 1"));
        }
        if self.inverse_max_iters < 1 {
            return Err(NclStreamError::new("inverse_max_iters must be >= 1"));
        }
        if self.boundary_bisect_iters == 0 || self.boundary_bisect_iters > 24 {
            return Err(NclStreamError::new(
                "boundary_bisect_iters must be in 1..=24",
            ));
        }
        if !self.max_step_jump_mult.is_finite() || self.max_step_jump_mult < 1.0 {
            return Err(NclStreamError::new(
                "max_step_jump_mult must be finite and >= 1.0",
            ));
        }
        if !self.subsample_ratio.is_finite()
            || self.subsample_ratio <= 0.0
            || self.subsample_ratio > 1.0
        {
            return Err(NclStreamError::new(
                "subsample_ratio must be finite and in (0, 1]",
            ));
        }
        if !self.newton_residual_sq_loose.is_finite() || self.newton_residual_sq_loose <= 0.0 {
            return Err(NclStreamError::new(
                "newton_residual_sq_loose must be finite and positive",
            ));
        }
        if !self.newton_max_cell_step.is_finite() || self.newton_max_cell_step <= 0.0 {
            return Err(NclStreamError::new(
                "newton_max_cell_step must be finite and positive",
            ));
        }
        if !self.swept_notch_ratio.is_finite()
            || self.swept_notch_ratio <= 0.0
            || self.swept_notch_ratio >= 1.0
        {
            return Err(NclStreamError::new(
                "swept_notch_ratio must be finite and in (0, 1)",
            ));
        }
        Ok(())
    }
}

/// Output buffers produced by [`trace_ncl_streamlines`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NclStreamResult {
    /// Flat packed `(P, 2)` data-space polyline vertices `[x0, y0, x1, y1, ...]`.
    pub data_points: Vec<f64>,
    /// Flat packed `(P, 2)` display-space polyline vertices `[dx0, dy0, dx1, dy1, ...]`.
    pub display_points: Vec<f64>,
    /// Monotonic vertex offsets of length `K + 1` (starts at `0`).
    pub curve_offsets: Vec<usize>,
    /// Flat packed `(A, 4)` arrowhead tips `[tip_x, tip_y, cos_ta, sin_ta]`.
    pub arrow_disp: Vec<f64>,
    /// Flat packed `(A, 2)` arrowhead data coordinates `[data_x, data_y]`.
    pub arrow_data: Vec<f64>,
    /// Parent curve index `0..K` for each arrowhead (length `A`).
    pub arrow_curve_idx: Vec<usize>,
}
