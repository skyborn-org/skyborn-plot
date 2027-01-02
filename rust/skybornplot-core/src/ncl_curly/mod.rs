//! Pure-Rust NCL-like curly-vector tracing, grid sampling, thinning, and arrow geometry kernels.

use std::fmt;

mod arrows;
mod collision;
pub(crate) mod grid;
pub(crate) mod spatial_hash;
mod stipple;
mod thinning;
mod trace;

#[cfg(test)]
mod tests;

/// Overflow- and underflow-guarded fast 2D Euclidean norm.
///
/// Avoids the external `libm::hypot` call in hot inner loops by using inline
/// `(x * x + y * y).sqrt()` whenever the squared norm is safely in the normal
/// IEEE-754 range, falling back to `f64::hypot` only for overflow, subnormal
/// underflow, or non-finite inputs.
#[inline(always)]
pub(crate) fn fast_hypot(x: f64, y: f64) -> f64 {
    let sq = x * x + y * y;
    if sq.is_finite() && (sq > 1e-300 || (x == 0.0 && y == 0.0)) {
        sq.sqrt()
    } else {
        x.hypot(y)
    }
}

/// Return whether `(x, y)` is finite and inside `[x0, x1] x [y0, y1]`.
#[inline]
pub(crate) fn viewport_contains(x0: f64, y0: f64, x1: f64, y1: f64, x: f64, y: f64) -> bool {
    x.is_finite() && y.is_finite() && x0 <= x && x <= x1 && y0 <= y && y <= y1
}

/// Clip segment `(start_x, start_y) -> (*end_x, *end_y)` to `[vx0, vx1] x [vy0, vy1]`.
/// Returns `true` if clipping occurred (or start is outside viewport).
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "viewport step clipper takes unpacked endpoint coordinates, viewport bounds, and step limits"
)]
pub(crate) fn clip_display_step_to_viewport(
    start_x: f64,
    start_y: f64,
    end_x: &mut f64,
    end_y: &mut f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
) -> bool {
    if !viewport_contains(
        viewport_x0,
        viewport_y0,
        viewport_x1,
        viewport_y1,
        start_x,
        start_y,
    ) {
        *end_x = start_x;
        *end_y = start_y;
        return true;
    }

    if viewport_contains(
        viewport_x0,
        viewport_y0,
        viewport_x1,
        viewport_y1,
        *end_x,
        *end_y,
    ) {
        return false;
    }

    let delta_x = *end_x - start_x;
    let delta_y = *end_y - start_y;
    if !delta_x.is_finite() || !delta_y.is_finite() {
        *end_x = start_x;
        *end_y = start_y;
        return true;
    }

    let mut factor = 1.0_f64;
    if delta_x < -1e-12 {
        let candidate = (viewport_x0 - start_x) / delta_x;
        if candidate < factor {
            factor = candidate;
        }
    } else if delta_x > 1e-12 {
        let candidate = (viewport_x1 - start_x) / delta_x;
        if candidate < factor {
            factor = candidate;
        }
    }

    if delta_y < -1e-12 {
        let candidate = (viewport_y0 - start_y) / delta_y;
        if candidate < factor {
            factor = candidate;
        }
    } else if delta_y > 1e-12 {
        let candidate = (viewport_y1 - start_y) / delta_y;
        if candidate < factor {
            factor = candidate;
        }
    }

    factor = factor.clamp(0.0, 1.0);
    *end_x = start_x + delta_x * factor;
    *end_y = start_y + delta_y * factor;
    true
}

pub use arrows::{build_filled_arrow_polygons, build_open_arrow_segments};
pub use collision::filter_non_overlapping_curves;
pub use grid::{
    compute_display_cell_valid, sample_display_grid, sample_grid_field, sample_grid_field_array,
};
pub use stipple::{
    generate_cell_candidates, generate_pattern_candidates, PatternConfig, PatternMode,
};
pub use thinning::{
    thin_display_candidates, thin_display_candidates_ordered, thin_display_candidates_with_aspect,
    thin_mapped_candidates, HexBinConfig, ThinMethod, DEFAULT_THIN_SEED,
};
pub use trace::{
    trace_ncl_direction, trace_ncl_direction_with_config, trace_ncl_glyphs_batch,
    trace_ncl_glyphs_batch_with_config, validate_display_curve, validate_display_curve_with_config,
    CurveValidationConfig, TraceControlConfig, DEFAULT_MAX_INFLECTION_MINOR_TURN_DEG,
    DEFAULT_MAX_INFLECTION_TOTAL_TURN_DEG, DEFAULT_MAX_STEP_FIELD_TURN_DEG,
    DEFAULT_MAX_STEP_TURN_DEG, DEFAULT_MAX_TORTUOSITY, DEFAULT_MAX_TOTAL_TURN_DEG,
    DEFAULT_MIN_SPEED_RATIO, DEFAULT_POLAR_LAT_LIMIT_DEG,
};

/// Error returned when an `ncl_curly` kernel receives invalid array dimensions or parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NclCurlyError {
    /// Human-readable description of the validation error.
    pub message: String,
}

impl NclCurlyError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for NclCurlyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for NclCurlyError {}

impl From<&str> for NclCurlyError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

impl From<String> for NclCurlyError {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

/// Anchor mode controlling how each glyph is integrated from its seed point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceAnchor {
    /// Integrate both backward and forward by half the target length and stitch around the center.
    Center,
    /// Integrate forward only from the seed point.
    Tail,
    /// Integrate backward only from the seed point and reverse into flow direction.
    Head,
}

impl TraceAnchor {
    /// Parse an anchor string (`"center"`, `"tail"`, or `"head"`).
    pub fn parse(value: &str) -> Result<Self, NclCurlyError> {
        match value {
            "center" => Ok(Self::Center),
            "tail" => Ok(Self::Tail),
            "head" => Ok(Self::Head),
            _ => Err(NclCurlyError::new(format!(
                "{value:?} is not a valid value for anchor; supported values are center, tail, head"
            ))),
        }
    }
}

/// Result of tracing a single forward or backward curly-vector branch.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceDirectionResult {
    /// Flat `(N, 2)` data-space polyline coordinates `[x0, y0, x1, y1, ...]`.
    pub curve: Vec<f64>,
    /// Optional flat `(N, 2)` display-space polyline coordinates when `return_display` is true.
    pub display_curve: Option<Vec<f64>>,
}

/// Result of sampling mapped display positions and optional local Jacobians on a display grid.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleDisplayGridResult {
    /// Flat `(N, 2)` mapped display coordinates (`NaN` for invalid rows).
    pub display_points: Vec<f64>,
    /// Optional flat `(N, 2, 2)` local Jacobians `[j00, j01, j10, j11]` when requested.
    pub jacobians: Option<Vec<f64>>,
    /// Per-point validity mask of length `N`.
    pub valid: Vec<bool>,
}

/// Result of expanding selected cells into interior candidate coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct CellCandidatesResult {
    /// Flat `(K, 2)` data-space candidate coordinates.
    pub candidate_points: Vec<f64>,
    /// Source cell index in `0..N` for each generated candidate.
    pub source_positions: Vec<usize>,
}

/// Result of building open-arrow polylines or filled-arrow triangles in display space.
#[derive(Debug, Clone, PartialEq)]
pub struct ArrowGeometryResult {
    /// Flat `(K, 3, 2)` vertex coordinates `[x0, y0, x1, y1, x2, y2, ...]`.
    pub vertices: Vec<f64>,
    /// Source curve index in `0..n_curves` for each valid arrow.
    pub source_positions: Vec<usize>,
}

/// Result of tracing a batch of curly-vector glyphs in parallel.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchTraceResult {
    /// Flat packed `(total_points, 2)` data-space curve vertices across all valid glyphs.
    pub data_points: Vec<f64>,
    /// Flat packed `(total_points, 2)` display-space curve vertices across all valid glyphs.
    pub display_points: Vec<f64>,
    /// Monotonic vertex offsets of length `valid_indices.len() + 1` (starts at `0`).
    pub curve_offsets: Vec<usize>,
    /// Original center indices in deterministic ascending order for each valid glyph.
    pub valid_indices: Vec<usize>,
    /// Number of direction-tracing branch calls truncated at `max_steps` before reaching target length.
    pub truncated_count: usize,
}
