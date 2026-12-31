//! Curly-vector streamline integration, curve validation, and parallel batch tracing.

use rayon::prelude::*;

use super::grid::{jacobian_det_is_valid, sample_state, GridInfo, SampleState};
use super::{
    clip_display_step_to_viewport, fast_hypot, viewport_contains, BatchTraceResult, NclCurlyError,
    TraceAnchor, TraceDirectionResult,
};

const PARALLEL_BATCH_TRACE_THRESHOLD: usize = 8;
const TRACE_BATCH_CHUNK_SIZE: usize = 64;

const MIN_ACCEPTED_TRACE_STEP_PX: f64 = 0.2;
const MAX_NATIVE_TRACE_STEPS: usize = 4096;
const RAD_TO_DEG: f64 = 180.0 / std::f64::consts::PI;

/// Default minimum local-to-seed wind speed ratio before a half-trace stops early.
pub const DEFAULT_MIN_SPEED_RATIO: f64 = 0.25;
/// Default maximum single-step physical wind vector turn in degrees during integration.
pub const DEFAULT_MAX_STEP_FIELD_TURN_DEG: f64 = 45.0;
/// Default maximum single-step display turning angle in degrees.
pub const DEFAULT_MAX_STEP_TURN_DEG: f64 = 36.0;
/// Default maximum cumulative display turning angle in degrees.
pub const DEFAULT_MAX_TOTAL_TURN_DEG: f64 = 95.0;
/// Default maximum cumulative display turning angle in degrees when a curve inflects.
pub const DEFAULT_MAX_INFLECTION_TOTAL_TURN_DEG: f64 = 45.0;
/// Default maximum minor-side turning angle in degrees when a curve inflects.
pub const DEFAULT_MAX_INFLECTION_MINOR_TURN_DEG: f64 = 10.0;
const INFLECTION_MINOR_EPSILON_DEG: f64 = 2.0;
/// Default maximum display arc-to-chord tortuosity ratio.
pub const DEFAULT_MAX_TORTUOSITY: f64 = 1.18;
/// Default polar latitude stop limit in degrees when `geographic_cos_lat` is enabled.
pub const DEFAULT_POLAR_LAT_LIMIT_DEG: f64 = 89.5;

const DEFAULT_COS_MAX_FIELD_TURN: f64 = std::f64::consts::FRAC_1_SQRT_2;
const DEFAULT_COS_MAX_STEP_TURN_LOWER: f64 = 0.809_016_994_374_947_5 - 1e-12;
const DEFAULT_COS_SQ_MAX_STEP_TURN_LOWER: f64 =
    DEFAULT_COS_MAX_STEP_TURN_LOWER * DEFAULT_COS_MAX_STEP_TURN_LOWER;

#[derive(Clone, Copy)]
struct PreparedValidation {
    config: CurveValidationConfig,
    cos_max_step_turn_lower: f64,
    cos_sq_max_step_turn_lower: f64,
}

impl PreparedValidation {
    #[inline]
    fn new(config: CurveValidationConfig) -> Self {
        let cos_max_step_turn_lower = if config.max_step_turn_deg == DEFAULT_MAX_STEP_TURN_DEG {
            DEFAULT_COS_MAX_STEP_TURN_LOWER
        } else {
            config.max_step_turn_deg.to_radians().cos() - 1e-12
        };
        let cos_sq_max_step_turn_lower = if config.max_step_turn_deg == DEFAULT_MAX_STEP_TURN_DEG {
            DEFAULT_COS_SQ_MAX_STEP_TURN_LOWER
        } else {
            cos_max_step_turn_lower * cos_max_step_turn_lower
        };
        Self {
            config,
            cos_max_step_turn_lower,
            cos_sq_max_step_turn_lower,
        }
    }
}

#[derive(Clone, Copy)]
struct PreparedTraceControl {
    min_speed_ratio_sq: f64,
    cos_max_field_turn: f64,
    validation: PreparedValidation,
}

impl PreparedTraceControl {
    #[inline]
    fn new(config: TraceControlConfig) -> Self {
        let cos_max_field_turn =
            if config.max_step_field_turn_deg == DEFAULT_MAX_STEP_FIELD_TURN_DEG {
                DEFAULT_COS_MAX_FIELD_TURN
            } else {
                config.max_step_field_turn_deg.to_radians().cos()
            };
        Self {
            min_speed_ratio_sq: config.min_speed_ratio * config.min_speed_ratio,
            cos_max_field_turn,
            validation: PreparedValidation::new(config.validation),
        }
    }
}

#[inline(always)]
fn state_within_field_turn(
    seed: &SampleState,
    next: &SampleState,
    min_speed_sq: f64,
    cos_limit: f64,
) -> bool {
    if next.speed_sq < min_speed_sq {
        return false;
    }
    let dot = seed.dir_x * next.dir_x + seed.dir_y * next.dir_y;
    dot.is_finite() && dot >= cos_limit
}

/// Configuration bounds for validating display-space curly-vector curves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurveValidationConfig {
    /// Maximum single-step display turning angle in degrees.
    pub max_step_turn_deg: f64,
    /// Maximum cumulative display turning angle in degrees.
    pub max_total_turn_deg: f64,
    /// Maximum cumulative turning angle allowed when a curve reverses curvature sign.
    pub max_inflection_total_turn_deg: f64,
    /// Maximum minor-side turning angle in degrees allowed when curvature reverses sign.
    pub max_inflection_minor_turn_deg: f64,
    /// Maximum allowed ratio of arc length to chord length.
    pub max_tortuosity: f64,
}

impl Default for CurveValidationConfig {
    fn default() -> Self {
        Self {
            max_step_turn_deg: DEFAULT_MAX_STEP_TURN_DEG,
            max_total_turn_deg: DEFAULT_MAX_TOTAL_TURN_DEG,
            max_inflection_total_turn_deg: DEFAULT_MAX_INFLECTION_TOTAL_TURN_DEG,
            max_inflection_minor_turn_deg: DEFAULT_MAX_INFLECTION_MINOR_TURN_DEG,
            max_tortuosity: DEFAULT_MAX_TORTUOSITY,
        }
    }
}

impl CurveValidationConfig {
    /// Validate that all curve quality thresholds are finite and within valid bounds.
    pub fn validate(&self) -> Result<(), NclCurlyError> {
        if !self.max_step_turn_deg.is_finite()
            || self.max_step_turn_deg <= 0.0
            || self.max_step_turn_deg > 180.0
        {
            return Err(NclCurlyError::new(
                "max_step_turn_deg must be finite and in (0, 180]",
            ));
        }
        if !self.max_total_turn_deg.is_finite() || self.max_total_turn_deg <= 0.0 {
            return Err(NclCurlyError::new(
                "max_total_turn_deg must be finite and positive",
            ));
        }
        if !self.max_inflection_total_turn_deg.is_finite()
            || self.max_inflection_total_turn_deg <= 0.0
        {
            return Err(NclCurlyError::new(
                "max_inflection_total_turn_deg must be finite and positive",
            ));
        }
        if !self.max_inflection_minor_turn_deg.is_finite()
            || self.max_inflection_minor_turn_deg < 0.0
        {
            return Err(NclCurlyError::new(
                "max_inflection_minor_turn_deg must be finite and non-negative",
            ));
        }
        if !self.max_tortuosity.is_finite() || self.max_tortuosity < 1.0 {
            return Err(NclCurlyError::new(
                "max_tortuosity must be finite and >= 1.0",
            ));
        }
        Ok(())
    }
}

#[inline(always)]
fn within_cyclic_step_jump(
    grid: &GridInfo,
    cur_x: f64,
    cur_y: f64,
    next: &SampleState,
    max_jump: f64,
) -> bool {
    if !grid.cyclic_x {
        return true;
    }
    let jump = fast_hypot(next.display_x - cur_x, next.display_y - cur_y);
    jump.is_finite() && jump <= max_jump
}

/// Configuration controlling streamline integration stagnation cutoffs and curve validation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraceControlConfig {
    /// Minimum local-to-seed wind speed ratio before a half-trace stops early (`0.0` disables).
    pub min_speed_ratio: f64,
    /// Maximum single-step physical vector direction turn in degrees during integration.
    pub max_step_field_turn_deg: f64,
    /// Whether the horizontal x-axis wraps periodically (`0..360` or open global longitude).
    pub cyclic_x: bool,
    /// Whether to apply `1 / cos(lat)` zonal metric scaling when mapping `(u, v)` through the display Jacobian.
    pub geographic_cos_lat: bool,
    /// Polar latitude stop limit in degrees when `geographic_cos_lat` is enabled (`(0, 90]`).
    pub polar_lat_limit_deg: f64,
    /// Validation thresholds applied to assembled curves.
    pub validation: CurveValidationConfig,
}

impl Default for TraceControlConfig {
    fn default() -> Self {
        Self {
            min_speed_ratio: DEFAULT_MIN_SPEED_RATIO,
            max_step_field_turn_deg: DEFAULT_MAX_STEP_FIELD_TURN_DEG,
            cyclic_x: false,
            geographic_cos_lat: false,
            polar_lat_limit_deg: DEFAULT_POLAR_LAT_LIMIT_DEG,
            validation: CurveValidationConfig::default(),
        }
    }
}

impl TraceControlConfig {
    /// Validate tracing control bounds and nested curve validation thresholds.
    pub fn validate(&self) -> Result<(), NclCurlyError> {
        if !self.min_speed_ratio.is_finite()
            || self.min_speed_ratio < 0.0
            || self.min_speed_ratio >= 1.0
        {
            return Err(NclCurlyError::new(
                "min_speed_ratio must be finite and in [0, 1)",
            ));
        }
        if !self.max_step_field_turn_deg.is_finite()
            || self.max_step_field_turn_deg <= 0.0
            || self.max_step_field_turn_deg > 180.0
        {
            return Err(NclCurlyError::new(
                "max_step_field_turn_deg must be finite and in (0, 180]",
            ));
        }
        if !self.polar_lat_limit_deg.is_finite()
            || self.polar_lat_limit_deg <= 0.0
            || self.polar_lat_limit_deg > 90.0
        {
            return Err(NclCurlyError::new(
                "polar_lat_limit_deg must be finite and in (0, 90]",
            ));
        }
        self.validation.validate()
    }
}

#[inline]
fn display_step_to_data(
    j00: f64,
    j01: f64,
    j10: f64,
    j11: f64,
    step_x: f64,
    step_y: f64,
) -> Option<(f64, f64)> {
    let det = jacobian_det_is_valid(j00, j01, j10, j11)?;
    let inv_det = 1.0 / det;
    let data_x = (j11 * step_x - j01 * step_y) * inv_det;
    let data_y = (-j10 * step_x + j00 * step_y) * inv_det;
    if data_x.is_finite() && data_y.is_finite() {
        Some((data_x, data_y))
    } else {
        None
    }
}

struct ProposedStep {
    candidate_x: f64,
    candidate_y: f64,
    candidate_display_x: f64,
    candidate_display_y: f64,
    display_step_x: f64,
    display_step_y: f64,
    actual_step: f64,
    clipped: bool,
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "trace step proposal takes unpacked grid fields, current state, and step-control parameters"
)]
fn propose_trace_step(
    grid: &GridInfo,
    current_data_x: f64,
    current_data_y: f64,
    current_display_x: f64,
    current_display_y: f64,
    corrected_display_x: f64,
    corrected_display_y: f64,
    step_dir_x: f64,
    step_dir_y: f64,
    step_length: f64,
    remaining: f64,
    j00: f64,
    j01: f64,
    j10: f64,
    j11: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
) -> Option<ProposedStep> {
    let mut candidate_display_x = corrected_display_x + step_dir_x * step_length;
    let mut candidate_display_y = corrected_display_y + step_dir_y * step_length;
    let clipped = clip_display_step_to_viewport(
        corrected_display_x,
        corrected_display_y,
        &mut candidate_display_x,
        &mut candidate_display_y,
        viewport_x0,
        viewport_y0,
        viewport_x1,
        viewport_y1,
    );

    let mut display_step_x = candidate_display_x - current_display_x;
    let mut display_step_y = candidate_display_y - current_display_y;
    if display_step_x * step_dir_x + display_step_y * step_dir_y <= 0.0 {
        return None;
    }

    let net_step = fast_hypot(display_step_x, display_step_y);
    if !net_step.is_finite() {
        return None;
    }
    let actual_step = if net_step > remaining && net_step > 1e-12 {
        let scale = remaining / net_step;
        display_step_x *= scale;
        display_step_y *= scale;
        candidate_display_x = current_display_x + display_step_x;
        candidate_display_y = current_display_y + display_step_y;
        remaining
    } else {
        net_step
    };

    let (data_step_x, data_step_y) =
        display_step_to_data(j00, j01, j10, j11, display_step_x, display_step_y)?;
    let candidate_x = current_data_x + data_step_x;
    let candidate_y = current_data_y + data_step_y;
    if !candidate_x.is_finite()
        || !candidate_y.is_finite()
        || !grid.contains_data(candidate_x, candidate_y)
    {
        return None;
    }

    Some(ProposedStep {
        candidate_x,
        candidate_y,
        candidate_display_x,
        candidate_display_y,
        display_step_x,
        display_step_y,
        actual_step,
        clipped,
    })
}

/// Trace a single direction into caller-supplied reusable `curve` / `display_curve` buffers.
///
/// Returns `(has_valid_curve, truncated)`. When `has_valid_curve` is `false`, buffers are cleared.
#[expect(
    clippy::too_many_arguments,
    reason = "directional curve tracer takes unpacked grid fields, start state, config, and reusable scratch buffers"
)]
fn trace_ncl_direction_into(
    grid: &GridInfo,
    u_data: &[f64],
    v_data: &[f64],
    display_data: &[f64],
    cell_valid_data: &[bool],
    start_x: f64,
    start_y: f64,
    initial_state: &SampleState,
    max_length_px: f64,
    direction_sign: f64,
    step_px: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    max_steps: usize,
    control: &PreparedTraceControl,
    curve: &mut Vec<f64>,
    mut display_curve: Option<&mut Vec<f64>>,
) -> (bool, bool) {
    curve.clear();
    if let Some(ref mut disp_buf) = display_curve {
        disp_buf.clear();
    }

    if grid.ny < 2
        || grid.nx < 2
        || !max_length_px.is_finite()
        || max_length_px <= 1e-6
        || !step_px.is_finite()
        || step_px <= 1e-6
        || !direction_sign.is_finite()
        || direction_sign == 0.0
        || !viewport_contains(
            viewport_x0,
            viewport_y0,
            viewport_x1,
            viewport_y1,
            initial_state.display_x,
            initial_state.display_y,
        )
    {
        return (false, false);
    }

    let max_steps = max_steps.clamp(1, MAX_NATIVE_TRACE_STEPS);
    let min_speed_sq = initial_state.speed_sq * control.min_speed_ratio_sq;
    let cos_max_field_turn = control.cos_max_field_turn;
    let cos_max_step_turn_lower = control.validation.cos_max_step_turn_lower;
    let cos_sq_max_step_turn_lower = control.validation.cos_sq_max_step_turn_lower;
    let max_step_turn_deg = control.validation.config.max_step_turn_deg;

    curve.push(start_x);
    curve.push(start_y);
    if let Some(ref mut disp_buf) = display_curve {
        disp_buf.push(initial_state.display_x);
        disp_buf.push(initial_state.display_y);
    }

    let mut current_data_x = start_x;
    let mut current_data_y = start_y;
    let mut current_state = *initial_state;
    let mut previous_display_x = 0.0;
    let mut previous_display_y = 0.0;
    let mut has_previous_display = false;
    let mut prev_seg: Option<(f64, f64, f64)> = None;
    let mut travelled = 0.0;

    for _step_index in 0..max_steps {
        let remaining = max_length_px - travelled;
        if !remaining.is_finite() || remaining <= 1e-6 {
            break;
        }

        let state = current_state;
        if state.speed_sq < min_speed_sq {
            break;
        }

        let current_display_x = state.display_x;
        let current_display_y = state.display_y;
        let (corrected_display_x, corrected_display_y, step_length) = if has_previous_display {
            let cx = current_display_x - (current_display_x - previous_display_x) * (1.0 / 3.0);
            let cy = current_display_y - (current_display_y - previous_display_y) * (1.0 / 3.0);
            // `back_len` only caps `step_length` on the final step when `step_px > remaining`.
            let sl = if step_px > remaining {
                let back_len = fast_hypot(current_display_x - cx, current_display_y - cy);
                step_px.min(remaining + back_len)
            } else {
                step_px
            };
            (cx, cy, sl)
        } else {
            (current_display_x, current_display_y, step_px.min(remaining))
        };

        if step_length <= 1e-6 {
            break;
        }

        let trial = match propose_trace_step(
            grid,
            current_data_x,
            current_data_y,
            current_display_x,
            current_display_y,
            corrected_display_x,
            corrected_display_y,
            direction_sign * state.dir_x,
            direction_sign * state.dir_y,
            step_length,
            remaining,
            state.j00,
            state.j01,
            state.j10,
            state.j11,
            viewport_x0,
            viewport_y0,
            viewport_x1,
            viewport_y1,
        ) {
            Some(step) => step,
            None => break,
        };

        let Some(next_state) = sample_state(
            grid,
            u_data,
            v_data,
            display_data,
            cell_valid_data,
            trial.candidate_x,
            trial.candidate_y,
        ) else {
            break;
        };
        if !state_within_field_turn(&state, &next_state, min_speed_sq, cos_max_field_turn)
            || !within_cyclic_step_jump(
                grid,
                current_display_x,
                current_display_y,
                &next_state,
                (step_px * 4.0).max(1.0),
            )
        {
            break;
        }

        let average_direction_x = direction_sign * (state.dir_x + next_state.dir_x);
        let average_direction_y = direction_sign * (state.dir_y + next_state.dir_y);
        let average_norm = fast_hypot(average_direction_x, average_direction_y);
        let chosen = if average_norm > 1e-12 {
            let inv_avg_norm = 1.0 / average_norm;
            let avg_dir_x = average_direction_x * inv_avg_norm;
            let avg_dir_y = average_direction_y * inv_avg_norm;
            let avg_j00 = 0.5 * (state.j00 + next_state.j00);
            let avg_j01 = 0.5 * (state.j01 + next_state.j01);
            let avg_j10 = 0.5 * (state.j10 + next_state.j10);
            let avg_j11 = 0.5 * (state.j11 + next_state.j11);

            match propose_trace_step(
                grid,
                current_data_x,
                current_data_y,
                current_display_x,
                current_display_y,
                corrected_display_x,
                corrected_display_y,
                avg_dir_x,
                avg_dir_y,
                step_length,
                remaining,
                avg_j00,
                avg_j01,
                avg_j10,
                avg_j11,
                viewport_x0,
                viewport_y0,
                viewport_x1,
                viewport_y1,
            ) {
                Some(step) => step,
                None => break,
            }
        } else {
            break;
        };

        let actual_step = chosen.actual_step;
        if actual_step <= MIN_ACCEPTED_TRACE_STEP_PX {
            break;
        }

        let Some(end_state) = sample_state(
            grid,
            u_data,
            v_data,
            display_data,
            cell_valid_data,
            chosen.candidate_x,
            chosen.candidate_y,
        ) else {
            break;
        };
        if !state_within_field_turn(&state, &end_state, min_speed_sq, cos_max_field_turn)
            || !within_cyclic_step_jump(
                grid,
                current_display_x,
                current_display_y,
                &end_state,
                (step_px * 4.0).max(actual_step * 4.0).max(1.0),
            )
        {
            break;
        }

        let cur_dx = chosen.display_step_x;
        let cur_dy = chosen.display_step_y;
        if let Some((prev_dx, prev_dy, prev_len)) = prev_seg {
            let seg_dot = prev_dx * cur_dx + prev_dy * cur_dy;
            let len_prod = prev_len * actual_step;
            let len_prod_sq = len_prod * len_prod;
            let fast_pass = len_prod > 0.0
                && len_prod_sq.is_finite()
                && if cos_max_step_turn_lower >= 0.0 {
                    seg_dot > 0.0 && seg_dot * seg_dot >= cos_sq_max_step_turn_lower * len_prod_sq
                } else {
                    seg_dot >= cos_max_step_turn_lower * len_prod
                };
            if !fast_pass {
                if !seg_dot.is_finite() || !len_prod.is_finite() || len_prod <= 0.0 {
                    break;
                }
                let cos_angle = (seg_dot / len_prod).clamp(-1.0, 1.0);
                if cos_angle < cos_max_step_turn_lower
                    || (cos_angle < 1.0 && cos_angle.acos() * RAD_TO_DEG > max_step_turn_deg)
                {
                    break;
                }
            }
        }

        curve.push(chosen.candidate_x);
        curve.push(chosen.candidate_y);
        if let Some(ref mut disp_buf) = display_curve {
            disp_buf.push(chosen.candidate_display_x);
            disp_buf.push(chosen.candidate_display_y);
        }

        previous_display_x = current_display_x;
        previous_display_y = current_display_y;
        has_previous_display = true;
        prev_seg = Some((cur_dx, cur_dy, actual_step));
        current_data_x = chosen.candidate_x;
        current_data_y = chosen.candidate_y;
        current_state = end_state;
        travelled += actual_step;

        if chosen.clipped {
            break;
        }
    }

    let point_count = curve.len() / 2;
    if point_count < 2 {
        curve.clear();
        if let Some(ref mut disp_buf) = display_curve {
            disp_buf.clear();
        }
        return (false, false);
    }

    let truncated = point_count == max_steps + 1 && travelled + 1e-6 < max_length_px;
    (true, truncated)
}

fn validate_trace_grid_inputs(
    u: &[f64],
    v: &[f64],
    display_grid: &[f64],
    cell_valid: &[bool],
    ny: usize,
    nx: usize,
    cyclic_x: bool,
) -> Result<bool, NclCurlyError> {
    let expected_nodes = ny
        .checked_mul(nx)
        .ok_or_else(|| NclCurlyError::new("grid dimensions overflow"))?;
    if u.len() != expected_nodes || v.len() != expected_nodes {
        return Err(NclCurlyError::new("u and v must share the same shape"));
    }
    let expected_display = expected_nodes
        .checked_mul(2)
        .ok_or_else(|| NclCurlyError::new("display_grid dimensions overflow"))?;
    if display_grid.len() != expected_display {
        return Err(NclCurlyError::new(
            "display_grid must match the u/v grid shape",
        ));
    }
    if ny < 2 || nx < 2 {
        return Ok(false);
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
    Ok(true)
}

/// Trace a single forward or backward curly-vector branch with explicit tracing controls.
#[expect(
    clippy::too_many_arguments,
    reason = "public directional trace API exposes flat grid, seed, and trace parameters alongside config"
)]
pub fn trace_ncl_direction_with_config(
    u: &[f64],
    v: &[f64],
    display_grid: &[f64],
    cell_valid: &[bool],
    ny: usize,
    nx: usize,
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    start_x: f64,
    start_y: f64,
    max_length_px: f64,
    direction_sign: f64,
    step_px: f64,
    _speed_scale: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    max_steps: usize,
    return_display: bool,
    config: TraceControlConfig,
) -> Result<Option<TraceDirectionResult>, NclCurlyError> {
    config.validate()?;
    if !step_px.is_finite() || step_px <= 0.0 {
        return Err(NclCurlyError::new("step_px must be finite and positive"));
    }
    if !validate_trace_grid_inputs(u, v, display_grid, cell_valid, ny, nx, config.cyclic_x)? {
        return Ok(None);
    }

    let Some(grid) = GridInfo::new(ny, nx, x_origin, y_origin, dx, dy, config.cyclic_x) else {
        return Ok(None);
    };
    let grid = grid.with_geographic(config.geographic_cos_lat, config.polar_lat_limit_deg)?;
    let Some(initial_state) = sample_state(&grid, u, v, display_grid, cell_valid, start_x, start_y)
    else {
        return Ok(None);
    };

    let clamped_steps = max_steps.clamp(1, MAX_NATIVE_TRACE_STEPS);
    let initial_cap = (clamped_steps + 1).min(64) * 2;
    let mut curve = Vec::with_capacity(initial_cap);
    let mut display_curve = if return_display {
        Some(Vec::with_capacity(initial_cap))
    } else {
        None
    };

    let control = PreparedTraceControl::new(config);
    let (ok, _) = trace_ncl_direction_into(
        &grid,
        u,
        v,
        display_grid,
        cell_valid,
        start_x,
        start_y,
        &initial_state,
        max_length_px,
        direction_sign,
        step_px,
        viewport_x0,
        viewport_y0,
        viewport_x1,
        viewport_y1,
        clamped_steps,
        &control,
        &mut curve,
        display_curve.as_mut(),
    );

    if !ok {
        return Ok(None);
    }

    Ok(Some(TraceDirectionResult {
        curve,
        display_curve,
    }))
}

/// Trace a single forward or backward curly-vector branch on regular gridded fields.
#[expect(
    clippy::too_many_arguments,
    reason = "public directional trace API exposes flat grid, seed, and integration parameters for FFI callers"
)]
pub fn trace_ncl_direction(
    u: &[f64],
    v: &[f64],
    display_grid: &[f64],
    cell_valid: &[bool],
    ny: usize,
    nx: usize,
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    start_x: f64,
    start_y: f64,
    max_length_px: f64,
    direction_sign: f64,
    step_px: f64,
    speed_scale: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    max_steps: usize,
    return_display: bool,
) -> Result<Option<TraceDirectionResult>, NclCurlyError> {
    trace_ncl_direction_with_config(
        u,
        v,
        display_grid,
        cell_valid,
        ny,
        nx,
        x_origin,
        y_origin,
        dx,
        dy,
        start_x,
        start_y,
        max_length_px,
        direction_sign,
        step_px,
        speed_scale,
        viewport_x0,
        viewport_y0,
        viewport_x1,
        viewport_y1,
        max_steps,
        return_display,
        TraceControlConfig::default(),
    )
}

fn validate_display_curve_slice(
    curve: &[f64],
    viewport_width: f64,
    viewport_height: f64,
    prepared: &PreparedValidation,
) -> bool {
    let config = &prepared.config;
    let n_points = curve.len() / 2;
    if n_points < 2 {
        return false;
    }
    if curve.iter().any(|v| !v.is_finite()) {
        return false;
    }

    let viewport_diag = fast_hypot(viewport_width, viewport_height);
    let use_jump_limit = viewport_diag.is_finite() && viewport_diag > 0.0;
    let jump_limit = if use_jump_limit {
        (viewport_diag * 0.35).max(1e-6)
    } else {
        0.0
    };
    let cos_max_step_turn_lower = prepared.cos_max_step_turn_lower;

    let mut valid_count = 0usize;
    let mut arc_length = 0.0;
    let mut total_turn = 0.0;
    let mut pos_turn = 0.0;
    let mut neg_turn = 0.0;
    let mut previous_turn_sign = 0i32;
    let mut sign_changes = 0usize;
    let mut prev_dir: Option<(f64, f64)> = None;

    for idx in 0..(n_points - 1) {
        let dx = curve[(idx + 1) * 2] - curve[idx * 2];
        let dy = curve[(idx + 1) * 2 + 1] - curve[idx * 2 + 1];
        let length = fast_hypot(dx, dy);
        if use_jump_limit && length > jump_limit {
            return false;
        }
        if length > 1e-6 {
            let inv_len = 1.0 / length;
            let cur_x = dx * inv_len;
            let cur_y = dy * inv_len;
            if let Some((px, py)) = prev_dir {
                let dot = (px * cur_x + py * cur_y).clamp(-1.0, 1.0);
                if dot < cos_max_step_turn_lower {
                    return false;
                }
                let angle = if dot >= 1.0 {
                    0.0
                } else {
                    dot.acos() * RAD_TO_DEG
                };
                if angle > config.max_step_turn_deg {
                    return false;
                }
                total_turn += angle;
                if total_turn > config.max_total_turn_deg {
                    return false;
                }

                let cross = px * cur_y - py * cur_x;
                if cross > 1e-6 {
                    pos_turn += angle;
                    if previous_turn_sign < 0 {
                        sign_changes += 1;
                    }
                    previous_turn_sign = 1;
                } else if cross < -1e-6 {
                    neg_turn += angle;
                    if previous_turn_sign > 0 {
                        sign_changes += 1;
                    }
                    previous_turn_sign = -1;
                }
                if sign_changes > 0 {
                    let minor_turn = pos_turn.min(neg_turn);
                    if minor_turn > config.max_inflection_minor_turn_deg
                        || (minor_turn > INFLECTION_MINOR_EPSILON_DEG
                            && total_turn > config.max_inflection_total_turn_deg)
                    {
                        return false;
                    }
                }
            }
            prev_dir = Some((cur_x, cur_y));
            arc_length += length;
            valid_count += 1;
        }
    }

    if valid_count < 1 {
        return false;
    }

    let chord_length = fast_hypot(
        curve[(n_points - 1) * 2] - curve[0],
        curve[(n_points - 1) * 2 + 1] - curve[1],
    );
    if arc_length <= 1e-6 || chord_length <= 1e-6 {
        return false;
    }

    let tortuosity = arc_length / chord_length;
    tortuosity <= config.max_tortuosity
}

/// Validate display-space curly-vector geometry using explicit validation thresholds.
pub fn validate_display_curve_with_config(
    display_curve: &[f64],
    viewport_width: f64,
    viewport_height: f64,
    config: CurveValidationConfig,
) -> Result<bool, NclCurlyError> {
    config.validate()?;
    if display_curve.len() % 2 != 0 {
        return Err(NclCurlyError::new("display_curve must have shape (N, 2)"));
    }
    let prepared = PreparedValidation::new(config);
    Ok(validate_display_curve_slice(
        display_curve,
        viewport_width,
        viewport_height,
        &prepared,
    ))
}

/// Validate display-space curly-vector geometry against jump, tortuosity, and turn-angle limits.
pub fn validate_display_curve(
    display_curve: &[f64],
    viewport_width: f64,
    viewport_height: f64,
) -> Result<bool, NclCurlyError> {
    validate_display_curve_with_config(
        display_curve,
        viewport_width,
        viewport_height,
        CurveValidationConfig::default(),
    )
}

#[inline]
pub(super) fn trace_step_budget(max_length_px: f64) -> usize {
    if !max_length_px.is_finite() || max_length_px <= 0.0 {
        return 1;
    }
    let required_steps = ((max_length_px / MIN_ACCEPTED_TRACE_STEP_PX).ceil() as usize)
        .saturating_add(1)
        .max(1);
    required_steps.min(MAX_NATIVE_TRACE_STEPS)
}

#[inline]
pub(super) fn reverse_xy_in_place(coords: &mut [f64]) {
    let n = coords.len() / 2;
    for i in 0..(n / 2) {
        let j = n - 1 - i;
        coords.swap(i * 2, j * 2);
        coords.swap(i * 2 + 1, j * 2 + 1);
    }
}

struct TraceScratch {
    bwd_curve: Vec<f64>,
    bwd_disp: Vec<f64>,
    fwd_curve: Vec<f64>,
    fwd_disp: Vec<f64>,
}

impl TraceScratch {
    fn new() -> Self {
        Self {
            bwd_curve: Vec::with_capacity(64),
            bwd_disp: Vec::with_capacity(64),
            fwd_curve: Vec::with_capacity(64),
            fwd_disp: Vec::with_capacity(64),
        }
    }
}

enum GlyphResultBuf {
    None,
    UseBwd,
    UseFwd,
}

#[inline(always)]
fn push_sample_pair(curve: &mut Vec<f64>, disp: &mut Vec<f64>, x: f64, y: f64, dx: f64, dy: f64) {
    curve.push(x);
    curve.push(y);
    disp.push(dx);
    disp.push(dy);
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "local tangent fallback helper takes unpacked grid fields, center coordinates, and glyph sizing parameters"
)]
fn build_local_tangent_fallback(
    grid: &GridInfo,
    u_data: &[f64],
    v_data: &[f64],
    display_data: &[f64],
    cell_valid_data: &[bool],
    start_x: f64,
    start_y: f64,
    initial_state: &SampleState,
    fallback_len: f64,
    anchor: TraceAnchor,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    viewport_width: f64,
    viewport_height: f64,
    control: &PreparedTraceControl,
    scratch: &mut TraceScratch,
) -> GlyphResultBuf {
    if !fallback_len.is_finite() || fallback_len <= MIN_ACCEPTED_TRACE_STEP_PX {
        return GlyphResultBuf::None;
    }
    let min_speed_sq = initial_state.speed_sq * control.min_speed_ratio_sq;
    let try_tangent_half = |direction_sign: f64, half_len: f64| -> Option<ProposedStep> {
        for scale in [1.0, 0.5] {
            let step_len = half_len * scale;
            if !step_len.is_finite() || step_len <= MIN_ACCEPTED_TRACE_STEP_PX {
                continue;
            }
            let Some(step) = propose_trace_step(
                grid,
                start_x,
                start_y,
                initial_state.display_x,
                initial_state.display_y,
                initial_state.display_x,
                initial_state.display_y,
                direction_sign * initial_state.dir_x,
                direction_sign * initial_state.dir_y,
                step_len,
                step_len,
                initial_state.j00,
                initial_state.j01,
                initial_state.j10,
                initial_state.j11,
                viewport_x0,
                viewport_y0,
                viewport_x1,
                viewport_y1,
            ) else {
                continue;
            };
            if step.actual_step <= MIN_ACCEPTED_TRACE_STEP_PX {
                continue;
            }
            let Some(end_state) = sample_state(
                grid,
                u_data,
                v_data,
                display_data,
                cell_valid_data,
                step.candidate_x,
                step.candidate_y,
            ) else {
                continue;
            };
            if state_within_field_turn(initial_state, &end_state, min_speed_sq, 0.0) {
                return Some(step);
            }
        }
        None
    };

    let (bwd, fwd) = match anchor {
        TraceAnchor::Center => {
            let half_len = fallback_len * 0.5;
            (
                try_tangent_half(-1.0, half_len),
                try_tangent_half(1.0, half_len),
            )
        }
        TraceAnchor::Tail => match try_tangent_half(1.0, fallback_len) {
            Some(f) => (None, Some(f)),
            None => return GlyphResultBuf::None,
        },
        TraceAnchor::Head => match try_tangent_half(-1.0, fallback_len) {
            Some(b) => (Some(b), None),
            None => return GlyphResultBuf::None,
        },
    };
    if bwd.is_none() && fwd.is_none() {
        return GlyphResultBuf::None;
    }

    scratch.bwd_curve.clear();
    scratch.bwd_disp.clear();
    if let Some(b) = bwd {
        push_sample_pair(
            &mut scratch.bwd_curve,
            &mut scratch.bwd_disp,
            b.candidate_x,
            b.candidate_y,
            b.candidate_display_x,
            b.candidate_display_y,
        );
    }
    push_sample_pair(
        &mut scratch.bwd_curve,
        &mut scratch.bwd_disp,
        start_x,
        start_y,
        initial_state.display_x,
        initial_state.display_y,
    );
    if let Some(f) = fwd {
        push_sample_pair(
            &mut scratch.bwd_curve,
            &mut scratch.bwd_disp,
            f.candidate_x,
            f.candidate_y,
            f.candidate_display_x,
            f.candidate_display_y,
        );
    }

    if scratch.bwd_curve.len() / 2 >= 2
        && validate_display_curve_slice(
            &scratch.bwd_disp,
            viewport_width,
            viewport_height,
            &control.validation,
        )
    {
        GlyphResultBuf::UseBwd
    } else {
        GlyphResultBuf::None
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-glyph tracer takes unpacked grid fields, glyph targets, config, and reusable scratch buffers"
)]
fn trace_single_glyph_scratch(
    grid: &GridInfo,
    u_data: &[f64],
    v_data: &[f64],
    display_data: &[f64],
    cell_valid_data: &[bool],
    start_x: f64,
    start_y: f64,
    total_length_px: f64,
    anchor: TraceAnchor,
    step_px: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    viewport_width: f64,
    viewport_height: f64,
    control: &PreparedTraceControl,
    scratch: &mut TraceScratch,
) -> (GlyphResultBuf, usize) {
    if !total_length_px.is_finite() || total_length_px <= 0.0 {
        return (GlyphResultBuf::None, 0);
    }

    // Sample initial state once across both branches and up to 4 retries.
    let Some(initial_state) = sample_state(
        grid,
        u_data,
        v_data,
        display_data,
        cell_valid_data,
        start_x,
        start_y,
    ) else {
        return (GlyphResultBuf::None, 0);
    };
    if !viewport_contains(
        viewport_x0,
        viewport_y0,
        viewport_x1,
        viewport_y1,
        initial_state.display_x,
        initial_state.display_y,
    ) {
        return (GlyphResultBuf::None, 0);
    }

    let mut current_length_px = total_length_px;
    let mut truncated_count = 0usize;

    for _attempt in 0..4 {
        let result_buf = if current_length_px <= 0.0 {
            GlyphResultBuf::None
        } else {
            match anchor {
                TraceAnchor::Center => {
                    let half_len = current_length_px * 0.5;
                    let max_steps = trace_step_budget(half_len);
                    let (has_bwd, bwd_trunc) = trace_ncl_direction_into(
                        grid,
                        u_data,
                        v_data,
                        display_data,
                        cell_valid_data,
                        start_x,
                        start_y,
                        &initial_state,
                        half_len,
                        -1.0,
                        step_px,
                        viewport_x0,
                        viewport_y0,
                        viewport_x1,
                        viewport_y1,
                        max_steps,
                        control,
                        &mut scratch.bwd_curve,
                        Some(&mut scratch.bwd_disp),
                    );
                    if bwd_trunc {
                        truncated_count += 1;
                    }

                    let (has_fwd, fwd_trunc) = trace_ncl_direction_into(
                        grid,
                        u_data,
                        v_data,
                        display_data,
                        cell_valid_data,
                        start_x,
                        start_y,
                        &initial_state,
                        half_len,
                        1.0,
                        step_px,
                        viewport_x0,
                        viewport_y0,
                        viewport_x1,
                        viewport_y1,
                        max_steps,
                        control,
                        &mut scratch.fwd_curve,
                        Some(&mut scratch.fwd_disp),
                    );
                    if fwd_trunc {
                        truncated_count += 1;
                    }

                    match (has_bwd, has_fwd) {
                        (false, false) => GlyphResultBuf::None,
                        (false, true) => GlyphResultBuf::UseFwd,
                        (true, false) => {
                            reverse_xy_in_place(&mut scratch.bwd_curve);
                            reverse_xy_in_place(&mut scratch.bwd_disp);
                            GlyphResultBuf::UseBwd
                        }
                        (true, true) => {
                            reverse_xy_in_place(&mut scratch.bwd_curve);
                            scratch.bwd_curve.extend_from_slice(&scratch.fwd_curve[2..]);
                            reverse_xy_in_place(&mut scratch.bwd_disp);
                            scratch.bwd_disp.extend_from_slice(&scratch.fwd_disp[2..]);
                            GlyphResultBuf::UseBwd
                        }
                    }
                }
                TraceAnchor::Tail => {
                    let max_steps = trace_step_budget(current_length_px);
                    let (has_fwd, fwd_trunc) = trace_ncl_direction_into(
                        grid,
                        u_data,
                        v_data,
                        display_data,
                        cell_valid_data,
                        start_x,
                        start_y,
                        &initial_state,
                        current_length_px,
                        1.0,
                        step_px,
                        viewport_x0,
                        viewport_y0,
                        viewport_x1,
                        viewport_y1,
                        max_steps,
                        control,
                        &mut scratch.fwd_curve,
                        Some(&mut scratch.fwd_disp),
                    );
                    if fwd_trunc {
                        truncated_count += 1;
                    }
                    if has_fwd {
                        GlyphResultBuf::UseFwd
                    } else {
                        GlyphResultBuf::None
                    }
                }
                TraceAnchor::Head => {
                    let max_steps = trace_step_budget(current_length_px);
                    let (has_bwd, bwd_trunc) = trace_ncl_direction_into(
                        grid,
                        u_data,
                        v_data,
                        display_data,
                        cell_valid_data,
                        start_x,
                        start_y,
                        &initial_state,
                        current_length_px,
                        -1.0,
                        step_px,
                        viewport_x0,
                        viewport_y0,
                        viewport_x1,
                        viewport_y1,
                        max_steps,
                        control,
                        &mut scratch.bwd_curve,
                        Some(&mut scratch.bwd_disp),
                    );
                    if bwd_trunc {
                        truncated_count += 1;
                    }
                    if has_bwd {
                        reverse_xy_in_place(&mut scratch.bwd_curve);
                        reverse_xy_in_place(&mut scratch.bwd_disp);
                        GlyphResultBuf::UseBwd
                    } else {
                        GlyphResultBuf::None
                    }
                }
            }
        };

        let disp_slice = match result_buf {
            GlyphResultBuf::None => None,
            GlyphResultBuf::UseBwd if scratch.bwd_curve.len() / 2 >= 2 => {
                Some(scratch.bwd_disp.as_slice())
            }
            GlyphResultBuf::UseFwd if scratch.fwd_curve.len() / 2 >= 2 => {
                Some(scratch.fwd_disp.as_slice())
            }
            _ => None,
        };
        if disp_slice.is_some_and(|disp| {
            validate_display_curve_slice(disp, viewport_width, viewport_height, &control.validation)
        }) {
            return (result_buf, truncated_count);
        }

        current_length_px *= 0.78;
        if current_length_px <= step_px {
            break;
        }
    }

    let fallback_len = current_length_px
        .min(step_px * 4.0)
        .max(step_px * 1.2)
        .min(total_length_px);
    let fallback_buf = build_local_tangent_fallback(
        grid,
        u_data,
        v_data,
        display_data,
        cell_valid_data,
        start_x,
        start_y,
        &initial_state,
        fallback_len,
        anchor,
        viewport_x0,
        viewport_y0,
        viewport_x1,
        viewport_y1,
        viewport_width,
        viewport_height,
        control,
        scratch,
    );
    (fallback_buf, truncated_count)
}

enum OffsetSink<'a> {
    Cumulative {
        offsets: &'a mut Vec<usize>,
        cursor: usize,
    },
    Counts(&'a mut Vec<usize>),
}

impl OffsetSink<'_> {
    #[inline]
    fn push_points(&mut self, n_pts: usize) {
        match self {
            OffsetSink::Cumulative { offsets, cursor } => {
                *cursor += n_pts;
                offsets.push(*cursor);
            }
            OffsetSink::Counts(counts) => counts.push(n_pts),
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "parallel glyph chunk worker takes unpacked grid slices, batch slices, config, and output buffers"
)]
fn trace_glyph_range(
    range: std::ops::Range<usize>,
    grid: &GridInfo,
    u: &[f64],
    v: &[f64],
    display_grid: &[f64],
    cell_valid: &[bool],
    centers: &[f64],
    target_lengths_px: &[f64],
    anchor: TraceAnchor,
    step_px: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    viewport_width: f64,
    viewport_height: f64,
    control: &PreparedTraceControl,
    scratch: &mut TraceScratch,
    data_points: &mut Vec<f64>,
    display_points: &mut Vec<f64>,
    valid_indices: &mut Vec<usize>,
    offset_sink: &mut OffsetSink<'_>,
) -> usize {
    let mut truncated_count = 0usize;
    for idx in range {
        let (which, trunc) = trace_single_glyph_scratch(
            grid,
            u,
            v,
            display_grid,
            cell_valid,
            centers[idx * 2],
            centers[idx * 2 + 1],
            target_lengths_px[idx],
            anchor,
            step_px,
            viewport_x0,
            viewport_y0,
            viewport_x1,
            viewport_y1,
            viewport_width,
            viewport_height,
            control,
            scratch,
        );
        truncated_count += trunc;
        let (curve_slice, disp_slice) = match which {
            GlyphResultBuf::None => continue,
            GlyphResultBuf::UseBwd => (&scratch.bwd_curve, &scratch.bwd_disp),
            GlyphResultBuf::UseFwd => (&scratch.fwd_curve, &scratch.fwd_disp),
        };
        data_points.extend_from_slice(curve_slice);
        display_points.extend_from_slice(disp_slice);
        offset_sink.push_points(curve_slice.len() / 2);
        valid_indices.push(idx);
    }
    truncated_count
}

struct ChunkBatchOutput {
    data_points: Vec<f64>,
    display_points: Vec<f64>,
    point_counts: Vec<usize>,
    valid_indices: Vec<usize>,
    truncated_count: usize,
}

/// Trace, stitch, validate, and retry a batch of curly-vector glyphs in parallel via Rayon
/// with explicit tracing and curve-validation controls.
#[expect(
    clippy::too_many_arguments,
    reason = "public batch glyph trace API exposes flat grid, center, and sizing parameters alongside config"
)]
pub fn trace_ncl_glyphs_batch_with_config(
    u: &[f64],
    v: &[f64],
    display_grid: &[f64],
    cell_valid: &[bool],
    ny: usize,
    nx: usize,
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    centers: &[f64],
    target_lengths_px: &[f64],
    anchor: TraceAnchor,
    step_px: f64,
    _speed_scale: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    config: TraceControlConfig,
) -> Result<BatchTraceResult, NclCurlyError> {
    config.validate()?;
    if !step_px.is_finite() || step_px <= 0.0 {
        return Err(NclCurlyError::new("step_px must be finite and positive"));
    }
    if centers.len() % 2 != 0 {
        return Err(NclCurlyError::new("centers must have shape (M, 2)"));
    }
    let n_centers = centers.len() / 2;
    if target_lengths_px.len() != n_centers {
        return Err(NclCurlyError::new(
            "target_lengths_px must have the same length as centers",
        ));
    }

    let has_cells =
        validate_trace_grid_inputs(u, v, display_grid, cell_valid, ny, nx, config.cyclic_x)?;
    let empty_result = || BatchTraceResult {
        data_points: Vec::new(),
        display_points: Vec::new(),
        curve_offsets: vec![0],
        valid_indices: Vec::new(),
        truncated_count: 0,
    };
    if !has_cells || n_centers == 0 {
        return Ok(empty_result());
    }

    let Some(grid) = GridInfo::new(ny, nx, x_origin, y_origin, dx, dy, config.cyclic_x) else {
        return Ok(empty_result());
    };
    let grid = grid.with_geographic(config.geographic_cos_lat, config.polar_lat_limit_deg)?;
    let viewport_width = viewport_x1 - viewport_x0;
    let viewport_height = viewport_y1 - viewport_y0;
    let control = PreparedTraceControl::new(config);

    if n_centers < PARALLEL_BATCH_TRACE_THRESHOLD {
        let mut scratch = TraceScratch::new();
        let mut data_points = Vec::with_capacity(n_centers * 32);
        let mut display_points = Vec::with_capacity(n_centers * 32);
        let mut curve_offsets = Vec::with_capacity(n_centers + 1);
        let mut valid_indices = Vec::with_capacity(n_centers);
        curve_offsets.push(0);
        let mut offset_sink = OffsetSink::Cumulative {
            offsets: &mut curve_offsets,
            cursor: 0,
        };
        let truncated_count = trace_glyph_range(
            0..n_centers,
            &grid,
            u,
            v,
            display_grid,
            cell_valid,
            centers,
            target_lengths_px,
            anchor,
            step_px,
            viewport_x0,
            viewport_y0,
            viewport_x1,
            viewport_y1,
            viewport_width,
            viewport_height,
            &control,
            &mut scratch,
            &mut data_points,
            &mut display_points,
            &mut valid_indices,
            &mut offset_sink,
        );

        return Ok(BatchTraceResult {
            data_points,
            display_points,
            curve_offsets,
            valid_indices,
            truncated_count,
        });
    }

    let n_chunks = n_centers.div_ceil(TRACE_BATCH_CHUNK_SIZE);
    let chunks: Vec<ChunkBatchOutput> = (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start = chunk_idx * TRACE_BATCH_CHUNK_SIZE;
            let end = (start + TRACE_BATCH_CHUNK_SIZE).min(n_centers);
            let count = end - start;
            let mut scratch = TraceScratch::new();
            let mut out = ChunkBatchOutput {
                data_points: Vec::with_capacity(count * 32),
                display_points: Vec::with_capacity(count * 32),
                point_counts: Vec::with_capacity(count),
                valid_indices: Vec::with_capacity(count),
                truncated_count: 0,
            };
            let mut offset_sink = OffsetSink::Counts(&mut out.point_counts);
            out.truncated_count = trace_glyph_range(
                start..end,
                &grid,
                u,
                v,
                display_grid,
                cell_valid,
                centers,
                target_lengths_px,
                anchor,
                step_px,
                viewport_x0,
                viewport_y0,
                viewport_x1,
                viewport_y1,
                viewport_width,
                viewport_height,
                &control,
                &mut scratch,
                &mut out.data_points,
                &mut out.display_points,
                &mut out.valid_indices,
                &mut offset_sink,
            );

            out
        })
        .collect();

    let mut total_coords = 0usize;
    let mut valid_count = 0usize;
    let mut truncated_count = 0usize;
    for chunk in &chunks {
        total_coords += chunk.data_points.len();
        valid_count += chunk.valid_indices.len();
        truncated_count += chunk.truncated_count;
    }

    let mut data_points = Vec::with_capacity(total_coords);
    let mut display_points = Vec::with_capacity(total_coords);
    let mut curve_offsets = Vec::with_capacity(valid_count + 1);
    let mut valid_indices = Vec::with_capacity(valid_count);
    curve_offsets.push(0);

    let mut point_cursor = 0usize;
    for chunk in chunks {
        data_points.extend_from_slice(&chunk.data_points);
        display_points.extend_from_slice(&chunk.display_points);
        for n_pts in chunk.point_counts {
            point_cursor += n_pts;
            curve_offsets.push(point_cursor);
        }
        valid_indices.extend_from_slice(&chunk.valid_indices);
    }

    Ok(BatchTraceResult {
        data_points,
        display_points,
        curve_offsets,
        valid_indices,
        truncated_count,
    })
}

/// Trace, stitch, validate, and retry a batch of curly-vector glyphs in parallel via Rayon.
///
/// Mirrors the Python `_build_ncl_curve` + `_trace_ncl_curve_with_display` + `validate_display_curve`
/// loop across `M` seed centers while preserving deterministic ascending center order.
#[expect(
    clippy::too_many_arguments,
    reason = "public batch glyph trace API exposes flat grid, center, and integration parameters for FFI callers"
)]
pub fn trace_ncl_glyphs_batch(
    u: &[f64],
    v: &[f64],
    display_grid: &[f64],
    cell_valid: &[bool],
    ny: usize,
    nx: usize,
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    centers: &[f64],
    target_lengths_px: &[f64],
    anchor: TraceAnchor,
    step_px: f64,
    speed_scale: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
) -> Result<BatchTraceResult, NclCurlyError> {
    trace_ncl_glyphs_batch_with_config(
        u,
        v,
        display_grid,
        cell_valid,
        ny,
        nx,
        x_origin,
        y_origin,
        dx,
        dy,
        centers,
        target_lengths_px,
        anchor,
        step_px,
        speed_scale,
        viewport_x0,
        viewport_y0,
        viewport_x1,
        viewport_y1,
        TraceControlConfig::default(),
    )
}
