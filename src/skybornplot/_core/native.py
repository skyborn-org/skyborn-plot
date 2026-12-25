"""Native-helper adapters extracted from ``vector_plot.py``."""

from __future__ import annotations

import math
import warnings

import numpy as np

from .._plot_rs.nclcurly import (
    build_filled_arrow_polygons as _rs_build_filled_arrow_polygons,
)
from .._plot_rs.nclcurly import (
    build_open_arrow_segments as _rs_build_open_arrow_segments,
)
from .._plot_rs.nclcurly import (
    filter_non_overlapping_curves as _rs_filter_non_overlapping_curves,
)
from .._plot_rs.nclcurly import (
    generate_cell_candidates as _rs_generate_cell_candidates,
)
from .._plot_rs.nclcurly import (
    generate_pattern_candidates as _rs_generate_pattern_candidates,
)
from .._plot_rs.nclcurly import sample_grid_field as _rs_sample_grid_field
from .._plot_rs.nclcurly import (
    sample_grid_field_array as _rs_sample_grid_field_array,
)
from .._plot_rs.nclcurly import (
    thin_display_candidates as _rs_thin_display_candidates,
)
from .._plot_rs.nclcurly import (
    thin_display_candidates_ordered as _rs_thin_display_candidates_ordered,
)
from .._plot_rs.nclcurly import (
    thin_mapped_candidates as _rs_thin_mapped_candidates,
)
from .._plot_rs.nclcurly import trace_ncl_direction as _rs_trace_ncl_direction
from .._plot_rs.nclcurly import (
    trace_ncl_glyphs_batch as _rs_trace_ncl_glyphs_batch,
)
from .._plot_rs.nclcurly import (
    validate_display_curve as _rs_validate_display_curve,
)

_MIN_ACCEPTED_TRACE_STEP_PX = 0.2
_MAX_NATIVE_TRACE_STEPS = 4096


def _as_f64(arr):
    if np.ma.isMaskedArray(arr):
        return np.asarray(
            np.ma.filled(np.ma.asarray(arr, dtype=np.float64), np.nan),
            dtype=np.float64,
        )
    if isinstance(arr, np.ndarray) and arr.dtype == np.float64:
        return arr
    return np.asarray(arr, dtype=np.float64)


def _as_intp(arr):
    if isinstance(arr, np.ndarray) and arr.dtype == np.intp:
        return arr
    return np.asarray(arr, dtype=np.intp)


def _trace_step_budget(max_length_px):
    """Return enough native steps to cover the requested display length."""
    max_length_px = float(max_length_px)
    if not np.isfinite(max_length_px) or max_length_px <= 0.0:
        return 1

    required_steps = max(
        int(math.ceil(max_length_px / _MIN_ACCEPTED_TRACE_STEP_PX)) + 1,
        1,
    )
    return min(required_steps, _MAX_NATIVE_TRACE_STEPS)


def _native_field_array(field):
    if np.ma.isMaskedArray(field):
        return np.asarray(
            np.ma.filled(np.ma.asarray(field, dtype=np.float64), np.nan),
            dtype=np.float64,
        )
    return _as_f64(field)


def _call_native_sample_grid_field(native_sampler, grid, field, xd, yd):
    cyclic_x = bool(getattr(grid, "cyclic_x", False))
    if native_sampler is _rs_sample_grid_field:
        return _rs_sample_grid_field(
            _native_field_array(field),
            float(grid.x_origin),
            float(grid.y_origin),
            float(grid.dx),
            float(grid.dy),
            float(xd),
            float(yd),
            cyclic_x,
        )

    kwargs = {
        "field": _native_field_array(field),
        "x_origin": float(grid.x_origin),
        "y_origin": float(grid.y_origin),
        "dx": float(grid.dx),
        "dy": float(grid.dy),
        "x": float(xd),
        "y": float(yd),
    }
    if cyclic_x:
        kwargs["cyclic_x"] = True
    value = native_sampler(**kwargs)
    if value is None:
        return None

    value = float(value)
    return value if np.isfinite(value) else None


def _call_native_sample_grid_field_array(
    native_sampler,
    grid,
    field,
    points,
    expected_shape,
):
    cyclic_x = bool(getattr(grid, "cyclic_x", False))
    if native_sampler is _rs_sample_grid_field_array:
        sampled = _rs_sample_grid_field_array(
            _native_field_array(field),
            float(grid.x_origin),
            float(grid.y_origin),
            float(grid.dx),
            float(grid.dy),
            _as_f64(points),
            cyclic_x,
        )
        if sampled.shape != tuple(expected_shape):
            return None
        return sampled

    kwargs = {
        "field": _native_field_array(field),
        "x_origin": float(grid.x_origin),
        "y_origin": float(grid.y_origin),
        "dx": float(grid.dx),
        "dy": float(grid.dy),
        "points": np.asarray(points, dtype=float),
    }
    if cyclic_x:
        kwargs["cyclic_x"] = True
    sampled = native_sampler(**kwargs)
    if sampled is None:
        return None

    sampled = np.asarray(sampled, dtype=float)
    if tuple(sampled.shape) != tuple(expected_shape):
        return None
    sampled[~np.isfinite(sampled)] = np.nan
    return sampled


def _call_native_thin_ncl_mapped_candidates(
    native_thinner,
    mapped_points,
    spacing_frac,
):
    if native_thinner is _rs_thin_mapped_candidates:
        return _as_intp(
            _rs_thin_mapped_candidates(
                _as_f64(mapped_points),
                float(spacing_frac),
            )
        )

    selected = native_thinner(
        mapped_points=np.asarray(mapped_points, dtype=float),
        spacing_frac=float(spacing_frac),
    )
    if selected is None:
        return None
    return np.asarray(selected, dtype=int).tolist()


def _call_native_filter_non_overlapping_curves(
    native_filter,
    display_points,
    curve_offsets,
    viewport,
    min_clearance_frac,
):
    """Filter overlapping packed display curves through the native collision kernel."""
    if native_filter is _rs_filter_non_overlapping_curves:
        return _as_intp(
            _rs_filter_non_overlapping_curves(
                _as_f64(display_points),
                _as_intp(curve_offsets),
                float(viewport.x0),
                float(viewport.y0),
                float(viewport.width),
                float(viewport.height),
                float(min_clearance_frac),
            )
        )

    selected = native_filter(
        display_points=np.asarray(display_points, dtype=float),
        curve_offsets=np.asarray(curve_offsets, dtype=np.intp),
        viewport_x0=float(viewport.x0),
        viewport_y0=float(viewport.y0),
        viewport_width=float(viewport.width),
        viewport_height=float(viewport.height),
        min_clearance_frac=float(min_clearance_frac),
    )
    if selected is None:
        return None
    return _as_intp(selected)


def _call_native_thin_ncl_display_candidates(
    native_thinner,
    display_points,
    viewport,
    spacing_frac,
    *,
    isotropic: bool = True,
):
    if native_thinner is _rs_thin_display_candidates:
        return _as_intp(
            _rs_thin_display_candidates(
                _as_f64(display_points),
                float(viewport.x0),
                float(viewport.y0),
                float(viewport.width),
                float(viewport.height),
                float(spacing_frac),
                bool(isotropic),
            )
        )

    kwargs = {
        "display_points": np.asarray(display_points, dtype=float),
        "viewport_x0": float(viewport.x0),
        "viewport_y0": float(viewport.y0),
        "viewport_width": float(viewport.width),
        "viewport_height": float(viewport.height),
        "spacing_frac": float(spacing_frac),
    }
    if not isotropic:
        kwargs["isotropic"] = False
    selected = native_thinner(**kwargs)
    if selected is None:
        return None
    return np.asarray(selected, dtype=int).tolist()


def _call_native_thin_display_candidates_ordered(
    native_thinner,
    display_points,
    viewport,
    spacing_frac,
    *,
    method: str = "greedy",
    priority=None,
    seed: int | None = None,
    isotropic: bool = True,
    hexbin_cleanup_frac: float = 0.5,
):
    """Thin display-space candidates with priority, hex-bin, or Poisson ordering."""
    prio_arr = None if priority is None else _as_f64(priority)
    seed_val = None if seed is None else int(seed)
    if native_thinner is _rs_thin_display_candidates_ordered:
        return _as_intp(
            _rs_thin_display_candidates_ordered(
                _as_f64(display_points),
                float(viewport.x0),
                float(viewport.y0),
                float(viewport.width),
                float(viewport.height),
                float(spacing_frac),
                str(method),
                prio_arr,
                seed_val,
                bool(isotropic),
                float(hexbin_cleanup_frac),
            )
        )

    selected = native_thinner(
        display_points=np.asarray(display_points, dtype=float),
        viewport_x0=float(viewport.x0),
        viewport_y0=float(viewport.y0),
        viewport_width=float(viewport.width),
        viewport_height=float(viewport.height),
        spacing_frac=float(spacing_frac),
        method=str(method),
        priority=prio_arr,
        seed=seed_val,
        isotropic=bool(isotropic),
        hexbin_cleanup_frac=float(hexbin_cleanup_frac),
    )
    if selected is None:
        return None
    return _as_intp(selected)


def _call_native_generate_cell_candidates(
    native_generator,
    corners,
    mapped_corners,
    source_points,
    spacing_fraction,
):
    if native_generator is _rs_generate_cell_candidates:
        return _rs_generate_cell_candidates(
            _as_f64(corners),
            _as_f64(mapped_corners),
            _as_f64(source_points),
            float(spacing_fraction),
        )

    generated = native_generator(
        corners=np.asarray(corners, dtype=float),
        mapped_corners=np.asarray(mapped_corners, dtype=float),
        source_points=np.asarray(source_points, dtype=float),
        spacing_frac=float(spacing_fraction),
    )
    candidate_points, source_positions = generated
    return (
        np.asarray(candidate_points, dtype=float),
        np.asarray(source_positions, dtype=int),
    )


def _call_native_generate_pattern_candidates(
    native_generator,
    corners,
    display_corners,
    viewport,
    spacing_fraction,
    *,
    pattern: str = "hex",
    angle: float | None = None,
    seed: int | None = None,
    poisson_attempts: int | None = None,
    max_candidates: int | None = None,
    seam_viewport_frac: float | None = None,
    seam_diag_ratio: float | None = None,
):
    """Generate global isotropic pattern dots clipped against display-space cell quads."""
    angle_val = None if angle is None else float(angle)
    seed_val = None if seed is None else int(seed)
    attempts_val = None if poisson_attempts is None else int(poisson_attempts)
    max_cand_val = None if max_candidates is None else int(max_candidates)
    seam_vp_val = None if seam_viewport_frac is None else float(seam_viewport_frac)
    seam_diag_val = None if seam_diag_ratio is None else float(seam_diag_ratio)
    if native_generator is _rs_generate_pattern_candidates:
        return _rs_generate_pattern_candidates(
            _as_f64(corners),
            _as_f64(display_corners),
            float(viewport.x0),
            float(viewport.y0),
            float(viewport.width),
            float(viewport.height),
            float(spacing_fraction),
            str(pattern),
            angle_val,
            seed_val,
            attempts_val,
            max_cand_val,
            seam_vp_val,
            seam_diag_val,
        )

    generated = native_generator(
        corners=np.asarray(corners, dtype=float),
        display_corners=np.asarray(display_corners, dtype=float),
        viewport_x0=float(viewport.x0),
        viewport_y0=float(viewport.y0),
        viewport_width=float(viewport.width),
        viewport_height=float(viewport.height),
        spacing_frac=float(spacing_fraction),
        pattern=str(pattern),
        angle=angle_val,
        seed=seed_val,
        poisson_attempts=attempts_val,
        max_candidates=max_cand_val,
        seam_viewport_frac=seam_vp_val,
        seam_diag_ratio=seam_diag_val,
    )
    candidate_points, source_positions = generated
    return (
        np.asarray(candidate_points, dtype=float),
        np.asarray(source_positions, dtype=int),
    )


def _call_native_build_open_arrow_segments(
    native_builder,
    display_points,
    curve_offsets,
    head_lengths_px,
    head_widths_px,
):
    """Build compact batched open-arrow display polylines ``(K, 3, 2)`` through the native kernel."""
    if native_builder is _rs_build_open_arrow_segments:
        return _rs_build_open_arrow_segments(
            _as_f64(display_points),
            _as_intp(curve_offsets),
            _as_f64(head_lengths_px),
            _as_f64(head_widths_px),
        )

    segments, source_positions = native_builder(
        display_points=np.asarray(display_points, dtype=float),
        curve_offsets=np.asarray(curve_offsets, dtype=np.intp),
        head_lengths_px=np.asarray(head_lengths_px, dtype=float),
        head_widths_px=np.asarray(head_widths_px, dtype=float),
    )
    segments = np.asarray(segments, dtype=float)
    source_positions = np.asarray(source_positions, dtype=int)
    if segments.ndim != 3 or segments.shape[1:] != (3, 2):
        return None
    if source_positions.shape != (segments.shape[0],):
        return None
    return segments, source_positions


def _call_native_build_filled_arrow_polygons(
    native_builder,
    display_points,
    curve_offsets,
    head_lengths_px,
    head_widths_px,
):
    """Build compact batched filled-arrow polygons through the native kernel."""
    if native_builder is _rs_build_filled_arrow_polygons:
        return _rs_build_filled_arrow_polygons(
            _as_f64(display_points),
            _as_intp(curve_offsets),
            _as_f64(head_lengths_px),
            _as_f64(head_widths_px),
        )

    polygons, source_positions = native_builder(
        display_points=np.asarray(display_points, dtype=float),
        curve_offsets=np.asarray(curve_offsets, dtype=np.intp),
        head_lengths_px=np.asarray(head_lengths_px, dtype=float),
        head_widths_px=np.asarray(head_widths_px, dtype=float),
    )
    polygons = np.asarray(polygons, dtype=float)
    source_positions = np.asarray(source_positions, dtype=int)
    if polygons.ndim != 3 or polygons.shape[1:] != (3, 2):
        return None
    if source_positions.shape != (polygons.shape[0],):
        return None
    return polygons, source_positions


def _call_native_trace_ncl_direction(
    native_tracer,
    native_trace_context,
    start_point,
    max_length_px,
    direction_sign,
    step_px,
    speed_scale,
):
    if native_trace_context is None:
        return None

    if native_tracer is _rs_trace_ncl_direction:
        max_steps = _trace_step_budget(max_length_px)
        cyclic_x = bool(getattr(native_trace_context, "cyclic_x", False))
        geographic_cos_lat = bool(
            getattr(native_trace_context, "geographic_cos_lat", False)
        )
        geo_kwargs = {"geographic_cos_lat": True} if geographic_cos_lat else {}
        curve = _rs_trace_ncl_direction(
            native_trace_context.u,
            native_trace_context.v,
            native_trace_context.display_grid,
            native_trace_context.cell_valid,
            native_trace_context.x_origin,
            native_trace_context.y_origin,
            native_trace_context.dx,
            native_trace_context.dy,
            float(start_point[0]),
            float(start_point[1]),
            float(max_length_px),
            float(direction_sign),
            float(step_px),
            float(speed_scale),
            native_trace_context.viewport_x0,
            native_trace_context.viewport_y0,
            native_trace_context.viewport_x1,
            native_trace_context.viewport_y1,
            max_steps,
            False,
            cyclic_x,
            **geo_kwargs,
        )
        if curve is None:
            return None
        if curve.shape[0] == max_steps + 1:
            warnings.warn(
                "curly-vector tracing reached max_steps; the returned curve may "
                "be truncated",
                RuntimeWarning,
                stacklevel=3,
            )
        return curve if curve.shape[0] >= 2 else None

    trace_kwargs = _trace_kwargs(
        native_trace_context,
        start_point,
        max_length_px,
        direction_sign,
        step_px,
        speed_scale,
    )
    curve = native_tracer(**trace_kwargs)
    if curve is None:
        return None
    curve = np.asarray(curve, dtype=float)
    if curve.ndim == 2 and curve.shape[0] == trace_kwargs["max_steps"] + 1:
        warnings.warn(
            "curly-vector tracing reached max_steps; the returned curve may "
            "be truncated",
            RuntimeWarning,
            stacklevel=3,
        )
    return (
        curve
        if curve.ndim == 2 and curve.shape[0] >= 2 and curve.shape[1] == 2
        else None
    )


def _trace_kwargs(
    native_trace_context,
    start_point,
    max_length_px,
    direction_sign,
    step_px,
    speed_scale,
):
    kwargs = {
        "u": native_trace_context.u,
        "v": native_trace_context.v,
        "display_grid": native_trace_context.display_grid,
        "cell_valid": native_trace_context.cell_valid,
        "x_origin": native_trace_context.x_origin,
        "y_origin": native_trace_context.y_origin,
        "dx": native_trace_context.dx,
        "dy": native_trace_context.dy,
        "start_x": float(start_point[0]),
        "start_y": float(start_point[1]),
        "max_length_px": float(max_length_px),
        "direction_sign": float(direction_sign),
        "step_px": float(step_px),
        "speed_scale": float(speed_scale),
        "viewport_x0": native_trace_context.viewport_x0,
        "viewport_y0": native_trace_context.viewport_y0,
        "viewport_x1": native_trace_context.viewport_x1,
        "viewport_y1": native_trace_context.viewport_y1,
        "max_steps": _trace_step_budget(max_length_px),
    }
    if bool(getattr(native_trace_context, "cyclic_x", False)):
        kwargs["cyclic_x"] = True
    if bool(getattr(native_trace_context, "geographic_cos_lat", False)):
        kwargs["geographic_cos_lat"] = True
    return kwargs


def _call_native_trace_ncl_direction_with_display(
    native_tracer,
    native_trace_context,
    start_point,
    max_length_px,
    direction_sign,
    step_px,
    speed_scale,
):
    if native_trace_context is None:
        return None

    if native_tracer is _rs_trace_ncl_direction:
        max_steps = _trace_step_budget(max_length_px)
        cyclic_x = bool(getattr(native_trace_context, "cyclic_x", False))
        geographic_cos_lat = bool(
            getattr(native_trace_context, "geographic_cos_lat", False)
        )
        geo_kwargs = {"geographic_cos_lat": True} if geographic_cos_lat else {}
        traced = _rs_trace_ncl_direction(
            native_trace_context.u,
            native_trace_context.v,
            native_trace_context.display_grid,
            native_trace_context.cell_valid,
            native_trace_context.x_origin,
            native_trace_context.y_origin,
            native_trace_context.dx,
            native_trace_context.dy,
            float(start_point[0]),
            float(start_point[1]),
            float(max_length_px),
            float(direction_sign),
            float(step_px),
            float(speed_scale),
            native_trace_context.viewport_x0,
            native_trace_context.viewport_y0,
            native_trace_context.viewport_x1,
            native_trace_context.viewport_y1,
            max_steps,
            True,
            cyclic_x,
            **geo_kwargs,
        )
        if traced is None:
            return None
        curve, display_curve = traced
        if curve.shape[0] < 2:
            return None
        if curve.shape[0] == max_steps + 1:
            travelled_px = np.linalg.norm(
                np.diff(display_curve, axis=0), axis=1
            ).sum()
            if travelled_px + 1e-6 < float(max_length_px):
                warnings.warn(
                    "curly-vector tracing reached max_steps before the requested "
                    "display length; the returned curve is truncated",
                    RuntimeWarning,
                    stacklevel=3,
                )
        return curve, display_curve

    trace_kwargs = _trace_kwargs(
        native_trace_context,
        start_point,
        max_length_px,
        direction_sign,
        step_px,
        speed_scale,
    )
    traced = native_tracer(
        **trace_kwargs,
        return_display=True,
    )
    if traced is None:
        return None

    curve, display_curve = traced
    curve = np.asarray(curve, dtype=float)
    display_curve = np.asarray(display_curve, dtype=float)
    if (
        curve.ndim != 2
        or display_curve.ndim != 2
        or curve.shape != display_curve.shape
        or curve.shape[0] < 2
        or curve.shape[1] != 2
    ):
        return None
    travelled_px = np.linalg.norm(np.diff(display_curve, axis=0), axis=1).sum()
    if curve.shape[0] == trace_kwargs["max_steps"] + 1 and travelled_px + 1e-6 < float(
        max_length_px
    ):
        warnings.warn(
            "curly-vector tracing reached max_steps before the requested "
            "display length; the returned curve is truncated",
            RuntimeWarning,
            stacklevel=3,
        )
    return curve, display_curve


def _call_native_validate_display_curve(native_validator, display_curve, viewport):
    if native_validator is _rs_validate_display_curve:
        return _rs_validate_display_curve(
            _as_f64(display_curve),
            float(viewport.width) if viewport is not None else 0.0,
            float(viewport.height) if viewport is not None else 0.0,
        )

    return bool(
        native_validator(
            display_curve=np.asarray(display_curve, dtype=float),
            viewport_width=float(viewport.width) if viewport is not None else 0.0,
            viewport_height=float(viewport.height) if viewport is not None else 0.0,
        )
    )


def _call_native_trace_ncl_glyphs_batch(
    native_batch_tracer,
    native_trace_context,
    centers,
    target_lengths_px,
    anchor,
    step_px,
    speed_scale,
    *,
    return_packed: bool = False,
):
    """Trace all selected curly-vector glyphs in a single Rayon-parallel native batch."""
    if native_trace_context is None:
        if return_packed:
            return (
                np.empty(0, dtype=np.intp),
                np.empty((0, 2), dtype=np.float64),
                np.empty((0, 2), dtype=np.float64),
                np.zeros(1, dtype=np.intp),
            )
        return [], [], []

    if native_batch_tracer is _rs_trace_ncl_glyphs_batch:
        centers_arr = _as_f64(centers)
        if centers_arr.ndim != 2 or centers_arr.shape[0] == 0:
            if return_packed:
                return (
                    np.empty(0, dtype=np.intp),
                    np.empty((0, 2), dtype=np.float64),
                    np.empty((0, 2), dtype=np.float64),
                    np.zeros(1, dtype=np.intp),
                )
            return [], [], []

        cyclic_x = bool(getattr(native_trace_context, "cyclic_x", False))
        geographic_cos_lat = bool(
            getattr(native_trace_context, "geographic_cos_lat", False)
        )
        geo_kwargs = {"geographic_cos_lat": True} if geographic_cos_lat else {}
        data_points, display_points, curve_offsets, valid_indices, truncated_count = (
            _rs_trace_ncl_glyphs_batch(
                native_trace_context.u,
                native_trace_context.v,
                native_trace_context.display_grid,
                native_trace_context.cell_valid,
                native_trace_context.x_origin,
                native_trace_context.y_origin,
                native_trace_context.dx,
                native_trace_context.dy,
                centers_arr,
                _as_f64(target_lengths_px),
                str(anchor),
                float(step_px),
                float(speed_scale),
                native_trace_context.viewport_x0,
                native_trace_context.viewport_y0,
                native_trace_context.viewport_x1,
                native_trace_context.viewport_y1,
                cyclic_x,
                **geo_kwargs,
            )
        )

        if truncated_count > 0:
            warnings.warn(
                "curly-vector tracing reached max_steps before the requested "
                "display length; the returned curve is truncated",
                RuntimeWarning,
                stacklevel=3,
            )

        if return_packed:
            return (
                _as_intp(valid_indices),
                _as_f64(data_points),
                _as_f64(display_points),
                _as_intp(curve_offsets),
            )

        offsets = curve_offsets.tolist()
        valid_list = valid_indices.tolist()
        n_valid = len(valid_list)
        curves = [
            data_points[offsets[i] : offsets[i + 1]] for i in range(n_valid)
        ]
        display_curves = [
            display_points[offsets[i] : offsets[i + 1]] for i in range(n_valid)
        ]
        return valid_list, curves, display_curves

    centers_arr = np.asarray(centers, dtype=float)
    if centers_arr.ndim != 2 or centers_arr.shape[0] == 0:
        if return_packed:
            return (
                np.empty(0, dtype=np.intp),
                np.empty((0, 2), dtype=np.float64),
                np.empty((0, 2), dtype=np.float64),
                np.zeros(1, dtype=np.intp),
            )
        return [], [], []

    lengths_arr = np.asarray(target_lengths_px, dtype=float)
    cyclic_x = bool(getattr(native_trace_context, "cyclic_x", False))
    batch_kwargs = {
        "u": native_trace_context.u,
        "v": native_trace_context.v,
        "display_grid": native_trace_context.display_grid,
        "cell_valid": native_trace_context.cell_valid,
        "x_origin": native_trace_context.x_origin,
        "y_origin": native_trace_context.y_origin,
        "dx": native_trace_context.dx,
        "dy": native_trace_context.dy,
        "centers": centers_arr,
        "target_lengths_px": lengths_arr,
        "anchor": str(anchor),
        "step_px": float(step_px),
        "speed_scale": float(speed_scale),
        "viewport_x0": native_trace_context.viewport_x0,
        "viewport_y0": native_trace_context.viewport_y0,
        "viewport_x1": native_trace_context.viewport_x1,
        "viewport_y1": native_trace_context.viewport_y1,
    }
    if cyclic_x:
        batch_kwargs["cyclic_x"] = True
    if bool(getattr(native_trace_context, "geographic_cos_lat", False)):
        batch_kwargs["geographic_cos_lat"] = True
    data_points, display_points, curve_offsets, valid_indices, truncated_count = (
        native_batch_tracer(**batch_kwargs)
    )

    if int(truncated_count) > 0:
        warnings.warn(
            "curly-vector tracing reached max_steps before the requested "
            "display length; the returned curve is truncated",
            RuntimeWarning,
            stacklevel=3,
        )

    if return_packed:
        return (
            _as_intp(valid_indices),
            _as_f64(data_points),
            _as_f64(display_points),
            _as_intp(curve_offsets),
        )

    n_valid = len(valid_indices)
    curves = [
        data_points[int(curve_offsets[i]) : int(curve_offsets[i + 1])]
        for i in range(n_valid)
    ]
    display_curves = [
        display_points[int(curve_offsets[i]) : int(curve_offsets[i + 1])]
        for i in range(n_valid)
    ]
    return [int(idx) for idx in valid_indices], curves, display_curves
