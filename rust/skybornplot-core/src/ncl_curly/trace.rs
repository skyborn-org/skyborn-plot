//! Curly-vector streamline integration, curve validation, and parallel batch tracing.

use rayon::prelude::*;

use super::grid::{sample_state, GridInfo};
use super::{BatchTraceResult, NclCurlyError, TraceAnchor, TraceDirectionResult};

const PARALLEL_BATCH_TRACE_THRESHOLD: usize = 8;

const MIN_ACCEPTED_TRACE_STEP_PX: f64 = 0.2;
const MAX_NATIVE_TRACE_STEPS: usize = 4096;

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
    let data_x = (j11 * step_x - j01 * step_y) / det;
    let data_y = (-j10 * step_x + j00 * step_y) / det;
    if data_x.is_finite() && data_y.is_finite() {
        Some((data_x, data_y))
    } else {
        None
    }
}

#[inline]
fn ncl_step_length_px(base_step_px: f64, _local_speed: f64, _speed_scale: f64) -> f64 {
    base_step_px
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

    let net_step = display_step_x.hypot(display_step_y);
    if !net_step.is_finite() {
        return None;
    }
    if net_step > remaining && net_step > 1e-12 {
        let scale = remaining / net_step;
        display_step_x *= scale;
        display_step_y *= scale;
        candidate_display_x = current_display_x + display_step_x;
        candidate_display_y = current_display_y + display_step_y;
    }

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
        clipped,
    })
}

struct TraceBranchOutput {
    curve: Vec<f64>,
    display_curve: Option<Vec<f64>>,
    truncated: bool,
}

#[allow(clippy::too_many_arguments)]
fn trace_ncl_direction_core(
    grid: &GridInfo,
    u_data: &[f64],
    v_data: &[f64],
    display_data: &[f64],
    cell_valid_data: &[bool],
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
) -> Option<TraceBranchOutput> {
    if grid.ny < 2 || grid.nx < 2 {
        return None;
    }

    let max_steps = max_steps.clamp(1, MAX_NATIVE_TRACE_STEPS);
    let initial_state = sample_state(
        grid,
        u_data,
        v_data,
        display_data,
        cell_valid_data,
        start_x,
        start_y,
    )?;

    if !max_length_px.is_finite() || max_length_px <= 1e-6 {
        return None;
    }

    let initial_cap = (max_steps + 1).min(64) * 2;
    let mut curve = Vec::with_capacity(initial_cap);
    curve.push(start_x);
    curve.push(start_y);

    let mut display_curve = if return_display {
        let mut buf = Vec::with_capacity(initial_cap);
        buf.push(initial_state.display_x);
        buf.push(initial_state.display_y);
        Some(buf)
    } else {
        None
    };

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
            initial_state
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
                Some(s) => s,
                None => break,
            }
        };

        let current_display_x = state.display_x;
        let current_display_y = state.display_y;
        let (corrected_display_x, corrected_display_y, back_len) = if has_previous_display {
            let cx = current_display_x - (current_display_x - previous_display_x) / 3.0;
            let cy = current_display_y - (current_display_y - previous_display_y) / 3.0;
            let bl = (current_display_x - cx).hypot(current_display_y - cy);
            (cx, cy, bl)
        } else {
            (current_display_x, current_display_y, 0.0)
        };

        let mut step_length = ncl_step_length_px(step_px, state.speed, speed_scale);
        if step_length > remaining + back_len {
            step_length = remaining + back_len;
        }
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
            let average_direction_x = direction_sign * (state.dir_x + next_state.dir_x);
            let average_direction_y = direction_sign * (state.dir_y + next_state.dir_y);
            let average_norm = average_direction_x.hypot(average_direction_y);
            if average_norm > 1e-12 {
                let avg_dir_x = average_direction_x / average_norm;
                let avg_dir_y = average_direction_y / average_norm;
                let average_speed = 0.5 * (state.speed + next_state.speed);
                let mut average_step = ncl_step_length_px(step_px, average_speed, speed_scale);
                if average_step > remaining + back_len {
                    average_step = remaining + back_len;
                }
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
                    average_step,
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
            }
        }

        let actual_step = (chosen.candidate_display_x - current_display_x)
            .hypot(chosen.candidate_display_y - current_display_y);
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
        return None;
    }

    let truncated = point_count == max_steps + 1 && travelled + 1e-6 < max_length_px;
    Some(TraceBranchOutput {
        curve,
        display_curve,
        truncated,
    })
}

fn validate_trace_grid_inputs(
    u: &[f64],
    v: &[f64],
    display_grid: &[f64],
    cell_valid: &[bool],
    ny: usize,
    nx: usize,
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
    let expected_cells = (ny - 1)
        .checked_mul(nx - 1)
        .ok_or_else(|| NclCurlyError::new("cell_valid dimensions overflow"))?;
    if cell_valid.len() != expected_cells {
        return Err(NclCurlyError::new(
            "cell_valid must have shape (ny-1, nx-1)",
        ));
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
    speed_scale: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    max_steps: usize,
    return_display: bool,
) -> Result<Option<TraceDirectionResult>, NclCurlyError> {
    if !validate_trace_grid_inputs(u, v, display_grid, cell_valid, ny, nx)? {
        return Ok(None);
    }

    let grid = GridInfo::new(ny, nx, x_origin, y_origin, dx, dy);
    Ok(trace_ncl_direction_core(
        &grid,
        u,
        v,
        display_grid,
        cell_valid,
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
    )
    .map(|branch| TraceDirectionResult {
        curve: branch.curve,
        display_curve: branch.display_curve,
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

    let viewport_diag = viewport_width.hypot(viewport_height);
    let use_jump_limit = viewport_diag.is_finite() && viewport_diag > 0.0;
    let jump_limit = if use_jump_limit {
        (viewport_diag * 0.35).max(1e-6)
    } else {
        0.0
    };

    let mut valid_count = 0usize;
    let mut arc_length = 0.0;
    let mut max_turn = 0.0;
    let mut total_turn = 0.0;
    let mut previous_turn_sign = 0i32;
    let mut sign_changes = 0usize;
    let mut prev_dir: Option<(f64, f64)> = None;

    for idx in 0..(n_points - 1) {
        let dx = curve[(idx + 1) * 2] - curve[idx * 2];
        let dy = curve[(idx + 1) * 2 + 1] - curve[idx * 2 + 1];
        let length = dx.hypot(dy);
        if use_jump_limit && length > jump_limit {
            return false;
        }
        if length > 1e-6 {
            let cur_x = dx / length;
            let cur_y = dy / length;
            if let Some((px, py)) = prev_dir {
                let dot = (px * cur_x + py * cur_y).clamp(-1.0, 1.0);
                let angle = dot.acos() * 180.0 / std::f64::consts::PI;
                if angle > max_turn {
                    max_turn = angle;
                }
                total_turn += angle;

                let cross = px * cur_y - py * cur_x;
                if cross.abs() > 1e-6 {
                    let current_turn_sign = if cross > 0.0 { 1 } else { -1 };
                    if previous_turn_sign != 0 && current_turn_sign * previous_turn_sign < 0 {
                        sign_changes += 1;
                    }
                    previous_turn_sign = current_turn_sign;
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

    let chord_length = (curve[(n_points - 1) * 2] - curve[0])
        .hypot(curve[(n_points - 1) * 2 + 1] - curve[1]);
    if arc_length <= 1e-6 || chord_length <= 1e-6 {
        return false;
    }

    let tortuosity = arc_length / chord_length;
    if tortuosity > 1.28 {
        return false;
    }
    if max_turn > 52.0 {
        return false;
    }
    if total_turn > 120.0 {
        return false;
    }
    if sign_changes > 0 && total_turn > 70.0 {
        return false;
    }
    true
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

#[allow(clippy::too_many_arguments)]
fn trace_single_glyph(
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
    speed_scale: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    viewport_width: f64,
    viewport_height: f64,
) -> (Option<(Vec<f64>, Vec<f64>)>, usize) {
    let mut current_length_px = total_length_px;
    let mut truncated_count = 0usize;

    for _attempt in 0..4 {
        let traced = if current_length_px <= 0.0 {
            None
        } else {
            match anchor {
                TraceAnchor::Center => {
                    let half_len = current_length_px / 2.0;
                    let max_steps = trace_step_budget(half_len);
                    let backward = trace_ncl_direction_core(
                        grid,
                        u_data,
                        v_data,
                        display_data,
                        cell_valid_data,
                        start_x,
                        start_y,
                        half_len,
                        -1.0,
                        step_px,
                        speed_scale,
                        viewport_x0,
                        viewport_y0,
                        viewport_x1,
                        viewport_y1,
                        max_steps,
                        true,
                    );
                    if let Some(ref b) = backward {
                        if b.truncated {
                            truncated_count += 1;
                        }
                    }

                    let forward = trace_ncl_direction_core(
                        grid,
                        u_data,
                        v_data,
                        display_data,
                        cell_valid_data,
                        start_x,
                        start_y,
                        half_len,
                        1.0,
                        step_px,
                        speed_scale,
                        viewport_x0,
                        viewport_y0,
                        viewport_x1,
                        viewport_y1,
                        max_steps,
                        true,
                    );
                    if let Some(ref f) = forward {
                        if f.truncated {
                            truncated_count += 1;
                        }
                    }

                    match (backward, forward) {
                        (None, None) => None,
                        (None, Some(f)) => {
                            let disp = f.display_curve.unwrap_or_default();
                            Some((f.curve, disp))
                        }
                        (Some(mut b), None) => {
                            reverse_xy_in_place(&mut b.curve);
                            let mut disp = b.display_curve.unwrap_or_default();
                            reverse_xy_in_place(&mut disp);
                            Some((b.curve, disp))
                        }
                        (Some(mut b), Some(f)) => {
                            reverse_xy_in_place(&mut b.curve);
                            b.curve.extend_from_slice(&f.curve[2..]);
                            let mut disp = b.display_curve.unwrap_or_default();
                            reverse_xy_in_place(&mut disp);
                            let f_disp = f.display_curve.unwrap_or_default();
                            disp.extend_from_slice(&f_disp[2..]);
                            Some((b.curve, disp))
                        }
                    }
                }
                TraceAnchor::Tail => {
                    let max_steps = trace_step_budget(current_length_px);
                    trace_ncl_direction_core(
                        grid,
                        u_data,
                        v_data,
                        display_data,
                        cell_valid_data,
                        start_x,
                        start_y,
                        current_length_px,
                        1.0,
                        step_px,
                        speed_scale,
                        viewport_x0,
                        viewport_y0,
                        viewport_x1,
                        viewport_y1,
                        max_steps,
                        true,
                    )
                    .map(|f| {
                        if f.truncated {
                            truncated_count += 1;
                        }
                        (f.curve, f.display_curve.unwrap_or_default())
                    })
                }
                TraceAnchor::Head => {
                    let max_steps = trace_step_budget(current_length_px);
                    trace_ncl_direction_core(
                        grid,
                        u_data,
                        v_data,
                        display_data,
                        cell_valid_data,
                        start_x,
                        start_y,
                        current_length_px,
                        -1.0,
                        step_px,
                        speed_scale,
                        viewport_x0,
                        viewport_y0,
                        viewport_x1,
                        viewport_y1,
                        max_steps,
                        true,
                    )
                    .map(|mut b| {
                        if b.truncated {
                            truncated_count += 1;
                        }
                        reverse_xy_in_place(&mut b.curve);
                        let mut disp = b.display_curve.unwrap_or_default();
                        reverse_xy_in_place(&mut disp);
                        (b.curve, disp)
                    })
                }
            }
        };

        if let Some((curve, display_curve)) = traced {
            if curve.len() / 2 >= 2
                && validate_display_curve_slice(&display_curve, viewport_width, viewport_height)
            {
                return (Some((curve, display_curve)), truncated_count);
            }
        }

        current_length_px *= 0.78;
        if current_length_px <= step_px {
            break;
        }
    }

    (None, truncated_count)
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
    speed_scale: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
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

    let has_cells = validate_trace_grid_inputs(u, v, display_grid, cell_valid, ny, nx)?;
    if !has_cells || n_centers == 0 {
        return Ok(BatchTraceResult {
            data_points: Vec::new(),
            display_points: Vec::new(),
            curve_offsets: vec![0],
            valid_indices: Vec::new(),
            truncated_count: 0,
        });
    }

    let grid = GridInfo::new(ny, nx, x_origin, y_origin, dx, dy);
    let viewport_width = viewport_x1 - viewport_x0;
    let viewport_height = viewport_y1 - viewport_y0;

    let run_one = |idx: usize| -> (Option<(Vec<f64>, Vec<f64>)>, usize) {
        trace_single_glyph(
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
            speed_scale,
            viewport_x0,
            viewport_y0,
            viewport_x1,
            viewport_y1,
            viewport_width,
            viewport_height,
        )
    };

    let per_center: Vec<(Option<(Vec<f64>, Vec<f64>)>, usize)> =
        if n_centers >= PARALLEL_BATCH_TRACE_THRESHOLD {
            (0..n_centers).into_par_iter().map(run_one).collect()
        } else {
            (0..n_centers).map(run_one).collect()
        };

    let mut total_points = 0usize;
    let mut valid_count = 0usize;
    let mut truncated_count = 0usize;
    for (curve_opt, trunc) in &per_center {
        truncated_count += *trunc;
        if let Some((curve, _)) = curve_opt {
            total_points += curve.len() / 2;
            valid_count += 1;
        }
    }

    let mut data_points = Vec::with_capacity(total_points * 2);
    let mut display_points = Vec::with_capacity(total_points * 2);
    let mut curve_offsets = Vec::with_capacity(valid_count + 1);
    let mut valid_indices = Vec::with_capacity(valid_count);
    curve_offsets.push(0);

    let mut point_cursor = 0usize;
    for (idx, (curve_opt, _)) in per_center.into_iter().enumerate() {
        if let Some((curve, display_curve)) = curve_opt {
            let n_pts = curve.len() / 2;
            data_points.extend_from_slice(&curve);
            display_points.extend_from_slice(&display_curve);
            point_cursor += n_pts;
            curve_offsets.push(point_cursor);
            valid_indices.push(idx);
        }
    }

    Ok(BatchTraceResult {
        data_points,
        display_points,
        curve_offsets,
        valid_indices,
        truncated_count,
    })
}
