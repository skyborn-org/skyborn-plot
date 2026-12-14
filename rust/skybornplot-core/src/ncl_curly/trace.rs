//! Curly-vector streamline integration, curve validation, and parallel batch tracing.

use rayon::prelude::*;

use super::grid::{sample_state, GridInfo, SampleState};
use super::{fast_hypot, BatchTraceResult, NclCurlyError, TraceAnchor, TraceDirectionResult};

const PARALLEL_BATCH_TRACE_THRESHOLD: usize = 8;
const TRACE_BATCH_CHUNK_SIZE: usize = 64;

const MIN_ACCEPTED_TRACE_STEP_PX: f64 = 0.2;
const MAX_NATIVE_TRACE_STEPS: usize = 4096;
const RAD_TO_DEG: f64 = 180.0 / std::f64::consts::PI;
// cos(52 deg) ≈ 0.6156614753256583; subtracting 1e-12 avoids any boundary false-reject
// before falling through to exact `dot.acos() * RAD_TO_DEG > 52.0`.
const COS_52_DEG_LOWER: f64 = 0.615_661_475_324;

#[inline]
fn display_step_to_data(
    j00: f64,
    j01: f64,
    j10: f64,
    j11: f64,
    step_x: f64,
    step_y: f64,
) -> Option<(f64, f64)> {
    let det = j00 * j11 - j01 * j10;
    if !det.is_finite() || det.abs() <= 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let data_x = (j11 * step_x - j01 * step_y) * inv_det;
    let data_y = (-j10 * step_x + j00 * step_y) * inv_det;
    if data_x.is_finite() && data_y.is_finite() {
        Some((data_x, data_y))
    } else {
        None
    }
}

#[inline]
fn viewport_contains(x0: f64, y0: f64, x1: f64, y1: f64, x: f64, y: f64) -> bool {
    x.is_finite() && y.is_finite() && x0 <= x && x <= x1 && y0 <= y && y <= y1
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn clip_display_step_to_viewport(
    start_x: f64,
    start_y: f64,
    end_x: &mut f64,
    end_y: &mut f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
) -> bool {
    // Reject out-of-viewport starts so zoomed plots never emit 1-step stubs outside axes bbox.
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

    let mut factor = 1.0;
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

struct ProposedStep {
    candidate_x: f64,
    candidate_y: f64,
    candidate_display_x: f64,
    candidate_display_y: f64,
    actual_step: f64,
    clipped: bool,
}

#[inline]
#[allow(clippy::too_many_arguments)]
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
        actual_step,
        clipped,
    })
}

/// Trace a single direction into caller-supplied reusable `curve` / `display_curve` buffers.
///
/// Returns `(has_valid_curve, truncated)`. When `has_valid_curve` is `false`, buffers are cleared.
#[allow(clippy::too_many_arguments)]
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

    curve.push(start_x);
    curve.push(start_y);
    if let Some(ref mut disp_buf) = display_curve {
        disp_buf.push(initial_state.display_x);
        disp_buf.push(initial_state.display_y);
    }

    let mut current_data_x = start_x;
    let mut current_data_y = start_y;
    let mut previous_display_x = 0.0;
    let mut previous_display_y = 0.0;
    let mut has_previous_display = false;
    let mut travelled = 0.0;

    for step_index in 0..max_steps {
        let remaining = max_length_px - travelled;
        if !remaining.is_finite() || remaining <= 1e-6 {
            break;
        }

        let state = if step_index == 0 {
            *initial_state
        } else {
            match sample_state(
                grid,
                u_data,
                v_data,
                display_data,
                cell_valid_data,
                current_data_x,
                current_data_y,
            ) {
                Some(s) => {
                    if grid.cyclic_x && has_previous_display {
                        let step_dist = fast_hypot(
                            s.display_x - previous_display_x,
                            s.display_y - previous_display_y,
                        );
                        if !step_dist.is_finite() || step_dist > (step_px * 4.0).max(1.0) {
                            break;
                        }
                    }
                    s
                }
                None => break,
            }
        };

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

        let mut chosen = match propose_trace_step(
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

        if let Some(next_state) = sample_state(
            grid,
            u_data,
            v_data,
            display_data,
            cell_valid_data,
            chosen.candidate_x,
            chosen.candidate_y,
        ) {
            if grid.cyclic_x {
                let jump = fast_hypot(
                    next_state.display_x - current_display_x,
                    next_state.display_y - current_display_y,
                );
                let max_jump = (step_px * 4.0).max(chosen.actual_step * 4.0).max(1.0);
                if !jump.is_finite() || jump > max_jump {
                    break;
                }
            }
            let average_direction_x = direction_sign * (state.dir_x + next_state.dir_x);
            let average_direction_y = direction_sign * (state.dir_y + next_state.dir_y);
            let average_norm = fast_hypot(average_direction_x, average_direction_y);
            if average_norm > 1e-12 {
                let inv_avg_norm = 1.0 / average_norm;
                let avg_dir_x = average_direction_x * inv_avg_norm;
                let avg_dir_y = average_direction_y * inv_avg_norm;
                let avg_j00 = 0.5 * (state.j00 + next_state.j00);
                let avg_j01 = 0.5 * (state.j01 + next_state.j01);
                let avg_j10 = 0.5 * (state.j10 + next_state.j10);
                let avg_j11 = 0.5 * (state.j11 + next_state.j11);

                chosen = match propose_trace_step(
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
                };
                if grid.cyclic_x {
                    if let Some(refined_state) = sample_state(
                        grid,
                        u_data,
                        v_data,
                        display_data,
                        cell_valid_data,
                        chosen.candidate_x,
                        chosen.candidate_y,
                    ) {
                        let jump = fast_hypot(
                            refined_state.display_x - current_display_x,
                            refined_state.display_y - current_display_y,
                        );
                        let max_jump = (step_px * 4.0).max(chosen.actual_step * 4.0).max(1.0);
                        if !jump.is_finite() || jump > max_jump {
                            break;
                        }
                    }
                }
            }
        }

        let actual_step = chosen.actual_step;
        if actual_step <= MIN_ACCEPTED_TRACE_STEP_PX {
            break;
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
        current_data_x = chosen.candidate_x;
        current_data_y = chosen.candidate_y;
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

/// Trace a single forward or backward curly-vector branch on regular gridded fields.
#[allow(clippy::too_many_arguments)]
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
    _speed_scale: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    max_steps: usize,
    return_display: bool,
    cyclic_x: bool,
) -> Result<Option<TraceDirectionResult>, NclCurlyError> {
    if !validate_trace_grid_inputs(u, v, display_grid, cell_valid, ny, nx, cyclic_x)? {
        return Ok(None);
    }

    let Some(grid) = GridInfo::new(ny, nx, x_origin, y_origin, dx, dy, cyclic_x) else {
        return Ok(None);
    };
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

#[inline]
fn validate_display_curve_slice(
    curve: &[f64],
    viewport_width: f64,
    viewport_height: f64,
) -> bool {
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

    let mut valid_count = 0usize;
    let mut arc_length = 0.0;
    let mut total_turn = 0.0;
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
                // Early exit before expensive `acos` when turn strictly exceeds 52 deg.
                if dot < COS_52_DEG_LOWER {
                    return false;
                }
                let angle = if dot >= 1.0 {
                    0.0
                } else {
                    dot.acos() * RAD_TO_DEG
                };
                if angle > 52.0 {
                    return false;
                }
                total_turn += angle;
                if total_turn > 120.0 {
                    return false;
                }

                let cross = px * cur_y - py * cur_x;
                if cross.abs() > 1e-6 {
                    let current_turn_sign = if cross > 0.0 { 1 } else { -1 };
                    if previous_turn_sign != 0 && current_turn_sign * previous_turn_sign < 0 {
                        sign_changes += 1;
                    }
                    previous_turn_sign = current_turn_sign;
                }
                if sign_changes > 0 && total_turn > 70.0 {
                    return false;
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
    tortuosity <= 1.28
}

/// Validate display-space curly-vector geometry against jump, tortuosity, and turn-angle limits.
pub fn validate_display_curve(
    display_curve: &[f64],
    viewport_width: f64,
    viewport_height: f64,
) -> Result<bool, NclCurlyError> {
    if display_curve.len() % 2 != 0 {
        return Err(NclCurlyError::new("display_curve must have shape (N, 2)"));
    }
    Ok(validate_display_curve_slice(
        display_curve,
        viewport_width,
        viewport_height,
    ))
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

#[allow(clippy::too_many_arguments)]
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
    scratch: &mut TraceScratch,
) -> (GlyphResultBuf, usize) {
    if !total_length_px.is_finite() || total_length_px <= 0.0 {
        return (GlyphResultBuf::None, 0);
    }

    // Sample initial state once across both branches and up to 4 retries.
    let Some(initial_state) =
        sample_state(grid, u_data, v_data, display_data, cell_valid_data, start_x, start_y)
    else {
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

        let valid = match result_buf {
            GlyphResultBuf::None => false,
            GlyphResultBuf::UseBwd => {
                scratch.bwd_curve.len() / 2 >= 2
                    && validate_display_curve_slice(
                        &scratch.bwd_disp,
                        viewport_width,
                        viewport_height,
                    )
            }
            GlyphResultBuf::UseFwd => {
                scratch.fwd_curve.len() / 2 >= 2
                    && validate_display_curve_slice(
                        &scratch.fwd_disp,
                        viewport_width,
                        viewport_height,
                    )
            }
        };

        if valid {
            return (result_buf, truncated_count);
        }

        current_length_px *= 0.78;
        if current_length_px <= step_px {
            break;
        }
    }

    (GlyphResultBuf::None, truncated_count)
}

struct ChunkBatchOutput {
    data_points: Vec<f64>,
    display_points: Vec<f64>,
    point_counts: Vec<usize>,
    valid_indices: Vec<usize>,
    truncated_count: usize,
}

/// Trace, stitch, validate, and retry a batch of curly-vector glyphs in parallel via Rayon.
///
/// Mirrors the Python `_build_ncl_curve` + `_trace_ncl_curve_with_display` + `validate_display_curve`
/// loop across `M` seed centers while preserving deterministic ascending center order.
#[allow(clippy::too_many_arguments)]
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
    _speed_scale: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    cyclic_x: bool,
) -> Result<BatchTraceResult, NclCurlyError> {
    if centers.len() % 2 != 0 {
        return Err(NclCurlyError::new("centers must have shape (M, 2)"));
    }
    let n_centers = centers.len() / 2;
    if target_lengths_px.len() != n_centers {
        return Err(NclCurlyError::new(
            "target_lengths_px must have the same length as centers",
        ));
    }

    let has_cells = validate_trace_grid_inputs(u, v, display_grid, cell_valid, ny, nx, cyclic_x)?;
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

    let Some(grid) = GridInfo::new(ny, nx, x_origin, y_origin, dx, dy, cyclic_x) else {
        return Ok(empty_result());
    };
    let viewport_width = viewport_x1 - viewport_x0;
    let viewport_height = viewport_y1 - viewport_y0;

    if n_centers < PARALLEL_BATCH_TRACE_THRESHOLD {
        let mut scratch = TraceScratch::new();
        let mut data_points = Vec::with_capacity(n_centers * 32);
        let mut display_points = Vec::with_capacity(n_centers * 32);
        let mut curve_offsets = Vec::with_capacity(n_centers + 1);
        let mut valid_indices = Vec::with_capacity(n_centers);
        curve_offsets.push(0);
        let mut point_cursor = 0usize;
        let mut truncated_count = 0usize;

        for idx in 0..n_centers {
            let (which, trunc) = trace_single_glyph_scratch(
                &grid,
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
                &mut scratch,
            );
            truncated_count += trunc;
            let (curve_slice, disp_slice) = match which {
                GlyphResultBuf::None => continue,
                GlyphResultBuf::UseBwd => (&scratch.bwd_curve, &scratch.bwd_disp),
                GlyphResultBuf::UseFwd => (&scratch.fwd_curve, &scratch.fwd_disp),
            };
            let n_pts = curve_slice.len() / 2;
            data_points.extend_from_slice(curve_slice);
            display_points.extend_from_slice(disp_slice);
            point_cursor += n_pts;
            curve_offsets.push(point_cursor);
            valid_indices.push(idx);
        }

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

            for idx in start..end {
                let (which, trunc) = trace_single_glyph_scratch(
                    &grid,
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
                    &mut scratch,
                );
                out.truncated_count += trunc;
                let (curve_slice, disp_slice) = match which {
                    GlyphResultBuf::None => continue,
                    GlyphResultBuf::UseBwd => (&scratch.bwd_curve, &scratch.bwd_disp),
                    GlyphResultBuf::UseFwd => (&scratch.fwd_curve, &scratch.fwd_disp),
                };
                out.data_points.extend_from_slice(curve_slice);
                out.display_points.extend_from_slice(disp_slice);
                out.point_counts.push(curve_slice.len() / 2);
                out.valid_indices.push(idx);
            }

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
