"""Pure NCL-style streamline engine and dynamic Matplotlib artist helpers."""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import numpy as np

from .._adapters.grid_prepare import (
    _extend_open_cyclic_fields,
    _normalize_density_pair,
    _resolve_cyclic_x_axis,
)
from .._artists import vector_artists as _artist_helpers
from .._plot_rs.nclstream import (
    build_streamline_arrow_geometry as _rs_build_streamline_arrow_geometry,
)
from .._plot_rs.nclstream import (
    compute_rectilinear_display_cell_valid as _rs_compute_rectilinear_display_cell_valid,
)
from .._plot_rs.nclstream import (
    sample_rectilinear_field_array as _rs_sample_rectilinear_field_array,
)
from .._plot_rs.nclstream import trace_ncl_streamlines as _rs_trace_ncl_streamlines
from .._shared.coords import (
    _extract_meshgrid_axes,
    _filled_float_array,
    _is_geographic_transform,
    _normalize_regular_grid_orientation,
)
from .._shared.style import (
    _is_bool_like,
    _normalize_artist_alpha,
    _normalize_choice,
    _normalize_ncl_preset,
)
from . import vector_engine as _vector_engine
from .geometry import _display_points_to_data
from .result import StreamlinePlotSet

_SUPPORTED_STREAMLINE_ARROWSTYLES = ("->", "-|>", "swept")
_SUPPORTED_INTERPOLATIONS = ("bessel", "linear")
_SUPPORTED_DIRECTIONS = ("both", "forward", "backward")
_DEFAULT_NCL_STREAMLINE_LINEWIDTH = 0.65
_DEFAULT_SEED_SPACING_FACTOR = 2.0
_STREAMLINE_NCL_KWARG_NAMES = (
    "density",
    "linewidth",
    "color",
    "vmin",
    "vmax",
    "cmap",
    "norm",
    "alpha",
    "facecolor",
    "edgecolor",
    "rasterized",
    "arrowsize",
    "arrowstyle",
    "transform",
    "zorder",
    "start_points",
    "integration_direction",
    "broken_streamlines",
    "step_size",
    "min_line_spacing",
    "min_distance",
    "min_arrow_spacing",
    "arrow_length",
    "arrow_half_angle_rad",
    "line_start_stride",
    "arrow_stride",
    "min_step_factor",
    "length_check_count",
    "crossover_check_count",
    "interpolation",
    "map_direction",
    "ncl_preset",
    "min_magnitude",
    "max_magnitude",
    "cyclic",
    "polar",
    "zero_field_label",
    "color_along_curve",
    "taper",
    "style",
    "taper_linewidth",
    "taper_alpha",
    "comet_head",
    "comet_head_size",
)


_SUPPORTED_STREAMLINE_STYLES = ("ncl", "comet")
_COMET_HEAD_SIDES = 12


def _validate_pair_bounds(
    pair: Any,
    name: str,
    *,
    lo_min: float = 0.0,
    hi_max: float | None = None,
) -> tuple[float, float]:
    if not isinstance(pair, (tuple, list, np.ndarray)) or len(pair) != 2:
        raise ValueError(f"{name} must be a 2-tuple of finite numbers")
    vals = []
    for idx, item in enumerate(pair):
        if _is_bool_like(item):
            raise ValueError(f"{name}[{idx}] must be numeric, not bool")
        fv = float(item)
        if not np.isfinite(fv) or fv < lo_min or (hi_max is not None and fv > hi_max):
            bound_msg = f"[{lo_min}, {hi_max}]" if hi_max is not None else f">= {lo_min}"
            raise ValueError(f"{name}[{idx}] must be finite and in {bound_msg}, got {item!r}")
        vals.append(fv)
    return vals[0], vals[1]


def _validate_comet_options(
    *,
    taper: bool,
    style: str | None,
    taper_linewidth: Any,
    taper_alpha: Any,
    comet_head: bool | None,
    comet_head_size: Any,
) -> tuple[bool, str, tuple[float, float] | None, tuple[float, float], bool, float]:
    if style is None:
        style_norm = "ncl"
    else:
        style_norm = _normalize_choice(style, "style", _SUPPORTED_STREAMLINE_STYLES)
    taper_eff = bool(taper) or (style_norm == "comet")
    lw_pair = (
        None
        if taper_linewidth is None
        else _validate_pair_bounds(taper_linewidth, "taper_linewidth", lo_min=0.0)
    )
    alpha_pair = _validate_pair_bounds(taper_alpha, "taper_alpha", lo_min=0.0, hi_max=1.0)
    head_size_val = _vector_engine._validate_required_positive_finite(
        comet_head_size, "comet_head_size"
    )
    use_head = (taper_eff if comet_head is None else bool(comet_head)) and taper_eff
    return taper_eff, style_norm, lw_pair, alpha_pair, use_head, head_size_val


def _compute_segment_arc_fractions(
    points: np.ndarray,
    offsets: np.ndarray,
    metric_points: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return contiguous 2-point segments ``(M, 2, 2)`` and normalized tail-to-head ``t`` ``(M,)``."""
    n_curves = max(len(offsets) - 1, 0)
    if n_curves == 0 or len(points) == 0:
        return np.empty((0, 2, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
    mpts = points if metric_points is None else metric_points
    seg_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    for idx in range(n_curves):
        s, e = int(offsets[idx]), int(offsets[idx + 1])
        if e - s < 2:
            continue
        pts = points[s:e]
        mp = mpts[s:e]
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        deltas = np.hypot(mp[1:, 0] - mp[:-1, 0], mp[1:, 1] - mp[:-1, 1])
        deltas = np.where(np.isfinite(deltas), deltas, 0.0)
        cum = np.concatenate(([0.0], np.cumsum(deltas)))
        total_len = float(cum[-1])
        if total_len > 0.0:
            t_mid = 0.5 * (cum[:-1] + cum[1:]) / total_len
        else:
            t_mid = np.linspace(0.0, 1.0, len(segs), dtype=np.float64)
        seg_parts.append(segs)
        t_parts.append(t_mid)
    if not seg_parts:
        return np.empty((0, 2, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.concatenate(seg_parts, axis=0), np.concatenate(t_parts, axis=0)


def _build_comet_head_polygons(
    tip_disp: np.ndarray,
    radius_px: float,
    artist_transform: Any,
    artist_inverse_transform: Any,
    is_polar_axes: bool,
    bake_display_geometry: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Build circular leading comet-head polygons in artist data coordinates."""
    if len(tip_disp) == 0:
        return np.empty((0, _COMET_HEAD_SIDES, 2), dtype=np.float64), np.empty(0, dtype=bool)
    angles = np.linspace(0.0, 2.0 * math.pi, _COMET_HEAD_SIDES, endpoint=False)
    unit_circle = np.column_stack([np.cos(angles), np.sin(angles)]) * float(radius_px)
    disp_polys = tip_disp[:, None, :] + unit_circle[None, :, :]
    data_pts = _display_points_to_data(
        artist_transform,
        disp_polys.reshape(-1, 2),
        inverse_transform=artist_inverse_transform,
        allow_partial=True,
    )
    if data_pts is None:
        return np.empty((0, _COMET_HEAD_SIDES, 2), dtype=np.float64), np.zeros(len(tip_disp), dtype=bool)
    data_polys = np.asarray(data_pts, dtype=np.float64).reshape(len(tip_disp), _COMET_HEAD_SIDES, 2)
    valid = np.isfinite(data_polys).all(axis=(1, 2))
    out = data_polys[valid]
    if bake_display_geometry and is_polar_axes and len(out) > 0:
        out = _vector_engine._unwrap_polar_arrow_vertices(out, tip_index=0)
    return out, valid


def _normalize_int(value: Any, name: str) -> int:
    if value is None or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, (float, np.floating)):
        numeric_f = float(value)
        if not np.isfinite(numeric_f) or not numeric_f.is_integer():
            raise ValueError(f"{name} must be an integer, got {value!r}")
        return int(numeric_f)
    try:
        return int(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name} must be an integer, got {value!r}") from err


def _normalize_positive_int(value: Any, name: str) -> int:
    numeric = _normalize_int(value, name)
    if numeric < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return numeric


def _normalize_density_scalar(density: Any) -> float:
    dx, dy = _normalize_density_pair(density)
    if not (np.isfinite(dx) and np.isfinite(dy)) or dx <= 0.0 or dy <= 0.0:
        raise ValueError(f"density must be positive and finite, got {density!r}")
    return float(np.mean((max(dx, 0.1), max(dy, 0.1))))


def _is_magnitude_color_spec(color: Any) -> bool:
    return isinstance(color, str) and color.strip().lower() == "magnitude"


def _resolve_period_x(x_coords: np.ndarray, cyclic_x: bool) -> float:
    return _resolve_cyclic_x_axis(x_coords, cyclic_x)[1]


def _prepare_rectilinear_axes_and_fields(
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    *,
    color: Any = None,
    linewidth: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any, Any]:
    """Validate and orient rectilinear 1D/meshgrid coordinates without uniform regridding."""
    x_norm, y_norm, u_norm, v_norm, color, linewidth = (
        _normalize_regular_grid_orientation(
            x,
            y,
            u,
            v,
            color=color,
            linewidth=linewidth,
        )
    )
    x_axis, y_axis = _extract_meshgrid_axes(x_norm, y_norm)
    x_coords = np.ascontiguousarray(_filled_float_array(x_axis), dtype=np.float64)
    y_coords = np.ascontiguousarray(_filled_float_array(y_axis), dtype=np.float64)

    if x_coords.ndim != 1 or x_coords.size < 2:
        raise ValueError("'x' must be 1D with at least 2 points")
    if y_coords.ndim != 1 or y_coords.size < 2:
        raise ValueError("'y' must be 1D with at least 2 points")
    if not np.all(np.isfinite(x_coords)) or not np.all(np.diff(x_coords) > 0.0):
        raise ValueError("'x' coordinates must be finite and strictly monotonic")
    if not np.all(np.isfinite(y_coords)) or not np.all(np.diff(y_coords) > 0.0):
        raise ValueError("'y' coordinates must be finite and strictly monotonic")

    u_arr = np.ascontiguousarray(
        _vector_engine._as_finite_or_nan_float64(u_norm), dtype=np.float64
    )
    v_arr = np.ascontiguousarray(
        _vector_engine._as_finite_or_nan_float64(v_norm), dtype=np.float64
    )
    expected_shape = (int(y_coords.size), int(x_coords.size))
    if u_arr.shape != expected_shape or v_arr.shape != expected_shape:
        raise ValueError("'u' and 'v' must match the shape of the (x, y) grid")

    return x_coords, y_coords, u_arr, v_arr, color, linewidth


def _validate_streamline_start_points(
    start_points: Any,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    *,
    cyclic_x: bool,
    period_x: float,
) -> np.ndarray | None:
    if start_points is None:
        return None
    points = np.array(start_points, dtype=np.float64, copy=True)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("'start_points' must be an (N, 2) array")
    if points.shape[0] == 0:
        return np.ascontiguousarray(points, dtype=np.float64)

    x_min = float(x_coords[0])
    x_max = float(x_coords[-1])
    y_min = float(y_coords[0])
    y_max = float(y_coords[-1])

    if cyclic_x and period_x > 0.0:
        finite_x = np.isfinite(points[:, 0])
        if np.any(finite_x):
            points[finite_x, 0] = x_min + np.mod(
                points[finite_x, 0] - x_min, float(period_x)
            )
        in_grid = (
            np.isfinite(points[:, 0])
            & (points[:, 1] >= y_min)
            & (points[:, 1] <= y_max)
        )
    else:
        in_grid = (
            (points[:, 0] >= x_min)
            & (points[:, 0] <= x_max)
            & (points[:, 1] >= y_min)
            & (points[:, 1] <= y_max)
        )

    if not np.all(in_grid):
        bad_idx = int(np.flatnonzero(~in_grid)[0])
        xd, yd = points[bad_idx]
        raise ValueError(f"Starting point ({xd}, {yd}) outside of data boundaries")

    return np.ascontiguousarray(points, dtype=np.float64)


def _compute_ncl_streamline_sizing(
    *,
    axes_bbox: Any,
    nx: int,
    ny: int,
    density_scalar: float,
    arrowsize: float,
    mean_lwd: float,
    step_size: float | None,
    min_line_spacing: float | None,
    min_distance: float | None,
    min_arrow_spacing: float | None,
    arrow_length: float | None,
) -> tuple[float, float, float, float, float, float, float]:
    """Compute resolution-independent NCL StreamlinePlot.c viewport pixel parameters."""
    vp_width = max(float(axes_bbox.width), 1.0)
    vp_height = max(float(axes_bbox.height), 1.0)
    sx = vp_width / max(float(nx), 1.0)
    sy = vp_height / max(float(ny), 1.0)
    cell_px = math.sqrt((sx * sx + sy * sy) / 2.0)

    if min_line_spacing is not None:
        min_line_spacing_px = float(min_line_spacing) * vp_width
    else:
        min_line_spacing_px = float(
            np.clip(0.5 * cell_px, 0.0045 * vp_width, 0.020 * vp_width)
        ) / max(density_scalar, 0.1)

    if step_size is not None:
        step_px = max(float(step_size) * vp_width, 0.25)
    else:
        base_step = float(np.clip(0.33 * cell_px, 0.0025 * vp_width, 0.012 * vp_width))
        capped_step = (
            min(base_step, 0.4 * min_line_spacing_px)
            if min_line_spacing_px > 0.0
            else base_step
        )
        step_px = max(0.75, capped_step)

    min_distance_px = (
        float(min_distance) * vp_width if min_distance is not None else 0.0
    )
    min_arrow_spacing_px = (
        float(min_arrow_spacing) * vp_width
        if min_arrow_spacing is not None
        else 0.0
    )

    if arrow_length is not None:
        base_arrow_px = float(arrow_length) * vp_width * float(arrowsize)
    else:
        base_arrow_px = float(
            np.clip(0.33 * cell_px, 0.0055 * vp_width, 0.0110 * vp_width)
        ) * float(arrowsize)
    lwd_comp = 1.0 + 0.15 * max(0.0, float(mean_lwd) - 1.0)
    arrow_length_px = max(base_arrow_px * lwd_comp, 1.0)
    return (
        step_px,
        min_line_spacing_px,
        min_distance_px,
        min_arrow_spacing_px,
        arrow_length_px,
        base_arrow_px,
        cell_px,
    )


def _compute_display_grid_and_validity(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    transform: Any,
    *,
    cyclic_x: bool,
    period_x: float = 360.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    node_x, node_y = np.meshgrid(x_coords, y_coords, indexing="xy")
    try:
        display_points = transform.transform(
            np.column_stack([node_x.ravel(), node_y.ravel()])
        )
    except Exception:  # noqa: BLE001
        return None

    display_grid = np.asarray(display_points, dtype=np.float64).reshape(
        len(y_coords), len(x_coords), 2
    )
    if np.isinf(display_grid).any():
        display_grid = np.where(np.isinf(display_grid), np.nan, display_grid)
    if not np.isfinite(display_grid).any():
        return None

    cell_valid = np.asarray(
        _rs_compute_rectilinear_display_cell_valid(
            x_coords,
            y_coords,
            display_grid,
            cyclic_x=bool(cyclic_x),
            period_x=float(period_x),
        ),
        dtype=bool,
    )
    return np.ascontiguousarray(display_grid, dtype=np.float64), np.ascontiguousarray(
        cell_valid, dtype=bool
    )


def _filter_arrows_by_kept_curves(
    arrow_disp: np.ndarray,
    arrow_data: np.ndarray,
    arrow_curve_idx: np.ndarray,
    keep_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(arrow_curve_idx) == 0 or np.all(keep_mask):
        return arrow_disp, arrow_data, arrow_curve_idx
    remap = np.full(len(keep_mask), -1, dtype=np.intp)
    remap[keep_mask] = np.arange(int(np.count_nonzero(keep_mask)), dtype=np.intp)
    mapped_idx = remap[arrow_curve_idx]
    valid = mapped_idx >= 0
    return arrow_disp[valid], arrow_data[valid], mapped_idx[valid]


def _streamline_ncl_impl(
    axes: Any,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    density: Any = 1,
    linewidth: Any = None,
    color: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: Any = None,
    norm: Any = None,
    alpha: float | None = None,
    facecolor: Any = None,
    edgecolor: Any = None,
    rasterized: bool | None = None,
    arrowsize: float = 1.0,
    arrowstyle: str = "->",
    transform: Any = None,
    zorder: float | None = None,
    start_points: Any = None,
    integration_direction: str = "both",
    broken_streamlines: bool = True,
    step_size: float | None = None,
    min_line_spacing: float | None = None,
    min_distance: float | None = None,
    min_arrow_spacing: float | None = None,
    arrow_length: float | None = None,
    arrow_half_angle_rad: float = 0.5,
    line_start_stride: int | None = None,
    arrow_stride: int = 2,
    min_step_factor: float = 2.0,
    length_check_count: int = 35,
    crossover_check_count: int = -99,
    interpolation: str = "bessel",
    map_direction: bool | None = None,
    ncl_preset: str | None = None,
    min_magnitude: float | None = None,
    max_magnitude: float | None = None,
    cyclic: bool = False,
    polar: bool = False,
    zero_field_label: str | bool | None = None,
    color_along_curve: bool = True,
    taper: bool = False,
    style: str | None = None,
    taper_linewidth: tuple[float, float] | None = None,
    taper_alpha: tuple[float, float] = (0.08, 0.95),
    comet_head: bool | None = None,
    comet_head_size: float = 2.2,
    *,
    regridded: bool = False,
    existing_result: StreamlinePlotSet | None = None,
    rebuild: Any = None,
) -> StreamlinePlotSet:
    """Execute NCL-faithful streamline tracing and dynamic artist management."""
    (
        taper_eff,
        style_norm,
        taper_lw_pair,
        taper_alpha_pair,
        use_comet_head,
        comet_head_size_val,
    ) = _validate_comet_options(
        taper=taper,
        style=style,
        taper_linewidth=taper_linewidth,
        taper_alpha=taper_alpha,
        comet_head=comet_head,
        comet_head_size=comet_head_size,
    )
    min_mag_bound, max_mag_bound = _vector_engine._validate_magnitude_bounds(
        min_magnitude, max_magnitude
    )
    resolved_zero_label = _vector_engine._resolve_zero_field_label(zero_field_label)
    arrowstyle = _normalize_choice(
        arrowstyle,
        "arrowstyle",
        _SUPPORTED_STREAMLINE_ARROWSTYLES,
        case_insensitive=False,
    )
    interpolation = _normalize_choice(
        interpolation, "interpolation", _SUPPORTED_INTERPOLATIONS
    )
    integration_direction = _normalize_choice(
        integration_direction, "integration_direction", _SUPPORTED_DIRECTIONS
    )
    ncl_preset = _normalize_ncl_preset(ncl_preset)
    alpha = _normalize_artist_alpha(alpha)
    density_scalar = _normalize_density_scalar(density)

    arrowsize_val = _vector_engine._validate_required_positive_finite(
        arrowsize, "arrowsize"
    )
    half_angle_val = _vector_engine._validate_required_positive_finite(
        arrow_half_angle_rad, "arrow_half_angle_rad"
    )
    if half_angle_val >= math.pi / 2.0:
        raise ValueError(
            f"arrow_half_angle_rad must be < pi/2, got {arrow_half_angle_rad!r}"
        )
    step_size_val = _vector_engine._validate_positive_finite_optional(
        step_size, "step_size"
    )
    min_line_spacing_val = _vector_engine._validate_positive_finite_optional(
        min_line_spacing, "min_line_spacing"
    )
    min_distance_val = _vector_engine._validate_non_negative_finite_optional(
        min_distance, "min_distance"
    )
    min_arrow_spacing_val = _vector_engine._validate_non_negative_finite_optional(
        min_arrow_spacing, "min_arrow_spacing"
    )
    arrow_length_val = _vector_engine._validate_positive_finite_optional(
        arrow_length, "arrow_length"
    )
    min_step_factor_val = _vector_engine._validate_required_positive_finite(
        min_step_factor, "min_step_factor", allow_zero=True
    )
    explicit_line_start_stride = (
        _normalize_positive_int(line_start_stride, "line_start_stride")
        if line_start_stride is not None
        else None
    )
    arrow_stride_val = _normalize_positive_int(arrow_stride, "arrow_stride")
    length_check_count_val = _normalize_positive_int(
        length_check_count, "length_check_count"
    )
    validated_crossover_count = _normalize_int(
        crossover_check_count, "crossover_check_count"
    )
    crossover_check_count_val = (
        0 if not broken_streamlines else validated_crossover_count
    )

    effective_map_direction = (
        (ncl_preset != "profile") if map_direction is None else bool(map_direction)
    )

    if existing_result is None:
        if polar:
            u, v = _vector_engine._convert_polar_to_cartesian(u, v)
        x_coords, y_coords, u_arr, v_arr, color, linewidth = (
            _prepare_rectilinear_axes_and_fields(
                x, y, u, v, color=color, linewidth=linewidth
            )
        )
        cyclic_x = bool(cyclic)
        magnitude = np.hypot(u_arr, v_arr)
    else:
        x_coords = x
        y_coords = y
        u_arr = u
        v_arr = v
        cyclic_x = bool(cyclic)
        magnitude = existing_result.magnitude

    has_closed_cyclic_endpoint, period_x = _resolve_cyclic_x_axis(x_coords, cyclic_x)
    grid_shape = (int(y_coords.size), int(x_coords.size))

    if zorder is None:
        zorder = mlines.Line2D.zorder
    if transform is None:
        transform = axes.transData
    if color is None:
        color = mpl.rcParams["text.color"]
    if linewidth is None:
        linewidth = _DEFAULT_NCL_STREAMLINE_LINEWIDTH

    resolved_color_input = magnitude if _is_magnitude_color_spec(color) else color
    x_extent_max = (
        float(x_coords[-1])
        if has_closed_cyclic_endpoint
        else (
            float(x_coords[0]) + float(period_x)
            if cyclic_x and len(x_coords) >= 2
            else float(x_coords[-1])
        )
    )
    _artist_helpers._update_axes_datalim_for_grid(
        axes,
        float(x_coords[0]),
        float(y_coords[0]),
        x_extent_max,
        float(y_coords[-1]),
        transform,
        existing_result=existing_result,
        x_minpos=_artist_helpers._min_positive_finite(x_coords),
        y_minpos=_artist_helpers._min_positive_finite(y_coords),
    )

    artist_transform, artist_inverse_transform, bake_display_geometry = (
        _vector_engine._resolve_artist_coordinate_context(axes, transform)
    )
    is_polar_axes = _vector_engine._is_matplotlib_polar_axes(axes)
    effective_target_crs = (
        getattr(axes, "projection", None) if regridded else transform
    )
    geographic_cos_lat = bool(
        effective_map_direction
        and _is_geographic_transform(axes, effective_target_crs)
    )

    valid_magnitude = magnitude[np.isfinite(magnitude)]
    use_filled_heads = (arrowstyle in ("-|>", "swept")) or use_comet_head
    if isinstance(edgecolor, str) and edgecolor.strip().lower() == "face":
        edgecolor = "face"

    if valid_magnitude.size == 0:
        use_empty_colormapping = _artist_helpers._should_use_empty_colormapping(
            resolved_color_input,
            grid_shape,
            cmap=cmap,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
            color_is_magnitude=_is_magnitude_color_spec(color),
        )
        return _artist_helpers._handle_empty_magnitude_result(
            axes,
            existing_result=existing_result,
            artist_transform=artist_transform,
            zorder=zorder,
            alpha=alpha,
            rasterized=rasterized,
            resolved_zero_label=resolved_zero_label,
            cmap=cmap,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
            use_colormapping=use_empty_colormapping,
            build_result_fn=lambda lc, zero_field_text: StreamlinePlotSet(
                lc,
                (),
                0.0,
                magnitude,
                zorder,
                artist_transform,
                axes,
                linewidth,
                color,
                lc.cmap
                if use_empty_colormapping
                else _artist_helpers._resolve_cmap(cmap, allow_none=True),
                lc.norm if use_empty_colormapping else norm,
                arrowsize_val,
                arrowstyle,
                start_points,
                integration_direction,
                density=density,
                ncl_preset=ncl_preset,
                map_direction=effective_map_direction,
                interpolation=interpolation,
                cyclic=cyclic_x,
                rasterized=rasterized,
                max_magnitude=None,
                min_magnitude=min_mag_bound,
                zero_field_text=zero_field_text,
            ),
        )

    (
        color_field,
        line_width_field,
        use_multicolor_lines,
        color_default,
        line_width_default,
        cmap,
        norm,
    ) = _artist_helpers._coerce_style_fields(
        resolved_color_input,
        linewidth,
        grid_shape,
        existing_result=existing_result,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
    )
    use_segment_colors = (bool(color_along_curve) or taper_eff) and use_multicolor_lines
    if color_field is not None:
        color_field = np.ascontiguousarray(color_field, dtype=np.float64)
    if line_width_field is not None:
        line_width_field = np.ascontiguousarray(line_width_field, dtype=np.float64)
        mean_lwd = float(line_width_default)
    else:
        mean_lwd = float(linewidth)

    validated_start_points = _validate_streamline_start_points(
        start_points,
        x_coords,
        y_coords,
        cyclic_x=cyclic_x,
        period_x=period_x,
    )

    (
        step_px,
        min_line_spacing_px,
        min_distance_px,
        min_arrow_spacing_px,
        arrow_length_px,
        base_arrow_px,
        cell_px,
    ) = _compute_ncl_streamline_sizing(
        axes_bbox=axes.bbox,
        nx=grid_shape[1],
        ny=grid_shape[0],
        density_scalar=density_scalar,
        arrowsize=arrowsize_val,
        mean_lwd=mean_lwd,
        step_size=step_size_val,
        min_line_spacing=min_line_spacing_val,
        min_distance=min_distance_val,
        min_arrow_spacing=min_arrow_spacing_val,
        arrow_length=arrow_length_val,
    )
    if explicit_line_start_stride is not None:
        line_start_stride_val = explicit_line_start_stride
    elif min_line_spacing_px > 0.0:
        seed_clearance_px = _DEFAULT_SEED_SPACING_FACTOR * min_line_spacing_px
        line_start_stride_val = max(1, int(0.75 * seed_clearance_px / max(cell_px, 1e-6)))
    else:
        line_start_stride_val = 2
    axes_width_px = max(float(axes.bbox.width), 1.0)
    resolution = float(step_px) / axes_width_px

    in_range_mask = np.isfinite(magnitude)
    if min_mag_bound is not None:
        in_range_mask &= magnitude >= min_mag_bound
    if max_mag_bound is not None:
        in_range_mask &= magnitude <= max_mag_bound
    in_range_magnitude = magnitude[in_range_mask]
    max_mag_for_result = (
        float(np.max(in_range_magnitude)) if in_range_magnitude.size > 0 else None
    )

    vx0 = float(axes.bbox.x0)
    vy0 = float(axes.bbox.y0)
    vx1 = float(axes.bbox.x1)
    vy1 = float(axes.bbox.y1)

    has_open_wrap_cell = bool(
        cyclic_x
        and ((float(x_coords[0]) + float(period_x)) - float(x_coords[-1]))
        > 1e-9 * float(period_x)
    )
    trace_x = x_coords
    trace_u = u_arr
    trace_v = v_arr
    grid_display = (
        _compute_display_grid_and_validity(
            trace_x,
            y_coords,
            transform,
            cyclic_x=cyclic_x,
            period_x=period_x,
        )
        if (vx1 > vx0 and vy1 > vy0 and in_range_magnitude.size > 0)
        else None
    )
    if (
        grid_display is not None
        and has_open_wrap_cell
        and not np.any(grid_display[1][:, -1])
    ):
        ext_x, _ = _extend_open_cyclic_fields(x_coords, period_x, dtype=np.float64)
        ext_display = _compute_display_grid_and_validity(
            ext_x,
            y_coords,
            transform,
            cyclic_x=True,
            period_x=period_x,
        )
        if ext_display is not None and np.any(ext_display[1][:, -1]):
            trace_x, [trace_u, trace_v] = _extend_open_cyclic_fields(
                x_coords, period_x, u_arr, v_arr, dtype=np.float64
            )
            grid_display = ext_display

    shaft_points = np.empty((0, 2), dtype=np.float64)
    packed_data_points = np.empty((0, 2), dtype=np.float64)
    packed_curve_offsets = np.zeros(1, dtype=np.intp)
    arrow_disp = np.empty((0, 4), dtype=np.float64)
    arrow_data = np.empty((0, 2), dtype=np.float64)
    arrow_curve_idx = np.empty(0, dtype=np.intp)

    if grid_display is not None and (
        validated_start_points is None or len(validated_start_points) > 0
    ):
        display_grid, cell_valid = grid_display
        (
            raw_data_points,
            raw_display_points,
            raw_curve_offsets,
            raw_arrow_disp,
            raw_arrow_data,
            raw_arrow_curve_idx,
        ) = _rs_trace_ncl_streamlines(
            trace_u,
            trace_v,
            trace_x,
            y_coords,
            display_grid,
            cell_valid,
            vx0,
            vy0,
            vx1,
            vy1,
            float(step_px),
            float(min_line_spacing_px),
            float(min_distance_px),
            float(min_arrow_spacing_px),
            float(arrow_length_px),
            line_start_stride_val,
            arrow_stride_val,
            float(min_step_factor_val),
            length_check_count_val,
            crossover_check_count_val,
            interpolation,
            bool(effective_map_direction),
            bool(geographic_cos_lat),
            bool(cyclic_x),
            float(period_x),
            min_mag_bound,
            max_mag_bound,
            integration_direction,
            validated_start_points,
            float(half_angle_val),
        )

        raw_data_points = np.asarray(raw_data_points, dtype=np.float64)
        raw_display_points = np.asarray(raw_display_points, dtype=np.float64)
        raw_curve_offsets = np.asarray(raw_curve_offsets, dtype=np.intp)
        arrow_disp = np.asarray(raw_arrow_disp, dtype=np.float64)
        arrow_data = np.asarray(raw_arrow_data, dtype=np.float64)
        arrow_curve_idx = np.asarray(raw_arrow_curve_idx, dtype=np.intp)

        if len(raw_curve_offsets) > 1:
            lengths = np.diff(raw_curve_offsets)
            if not np.all(lengths >= 2):
                keep_len = lengths >= 2
                raw_data_points, raw_display_points, raw_curve_offsets = (
                    _vector_engine._repack_selected_packed_arrays(
                        raw_curve_offsets,
                        keep_len,
                        raw_data_points,
                        raw_display_points,
                    )
                )
                arrow_disp, arrow_data, arrow_curve_idx = (
                    _filter_arrows_by_kept_curves(
                        arrow_disp, arrow_data, arrow_curve_idx, keep_len
                    )
                )

        if len(raw_curve_offsets) > 1:
            if bake_display_geometry:
                shaft_points, _, packed_curve_offsets, keep = (
                    _vector_engine._bake_packed_display_curves(
                        raw_display_points,
                        raw_curve_offsets,
                        artist_transform,
                        artist_inverse_transform,
                        _display_points_to_data,
                    )
                )
                if is_polar_axes and len(shaft_points) > 0:
                    shaft_points = _vector_engine._unwrap_polar_packed_curves(
                        shaft_points, packed_curve_offsets
                    )
                if np.all(keep):
                    packed_data_points = raw_data_points
                elif np.any(keep):
                    (packed_data_points,) = (
                        _vector_engine._repack_selected_packed_arrays(
                            raw_curve_offsets, keep, raw_data_points
                        )[:1]
                    )
                    arrow_disp, arrow_data, arrow_curve_idx = (
                        _filter_arrows_by_kept_curves(
                            arrow_disp, arrow_data, arrow_curve_idx, keep
                        )
                    )
                else:
                    packed_data_points = np.empty((0, 2), dtype=np.float64)
                    arrow_disp = np.empty((0, 4), dtype=np.float64)
                    arrow_data = np.empty((0, 2), dtype=np.float64)
                    arrow_curve_idx = np.empty(0, dtype=np.intp)
            else:
                shaft_points = raw_data_points
                packed_data_points = raw_data_points
                packed_curve_offsets = raw_curve_offsets

    n_valid = max(len(packed_curve_offsets) - 1, 0)

    def _sample_field(field: np.ndarray, points: np.ndarray) -> np.ndarray:
        return np.asarray(
            _rs_sample_rectilinear_field_array(
                field,
                x_coords,
                y_coords,
                np.ascontiguousarray(points, dtype=np.float64),
                cyclic_x=bool(cyclic_x),
                period_x=float(period_x),
            ),
            dtype=np.float64,
        )

    curve_linewidths = None
    curve_scalars = None
    vertex_scalars = None
    arrow_scalars = None
    arrow_lwd_values = None

    if n_valid > 0 and (line_width_field is not None or use_multicolor_lines):
        mid_indices = (
            packed_curve_offsets[:-1] + packed_curve_offsets[1:]
        ) // 2
        mid_points = packed_data_points[mid_indices]

        if line_width_field is not None:
            raw_widths = _sample_field(line_width_field, mid_points)
            curve_linewidths = np.where(
                np.isfinite(raw_widths), raw_widths, float(line_width_default)
            )
            if len(arrow_data) > 0:
                raw_arrow_widths = _sample_field(line_width_field, arrow_data)
                arrow_lwd_values = np.where(
                    np.isfinite(raw_arrow_widths),
                    raw_arrow_widths,
                    curve_linewidths[arrow_curve_idx],
                )

        if use_segment_colors:
            raw_v_colors = _sample_field(color_field, packed_data_points)
            vertex_scalars = np.where(np.isfinite(raw_v_colors), raw_v_colors, np.nan)
            if len(arrow_data) > 0:
                arrow_scalars = _sample_field(color_field, arrow_data)
        elif use_multicolor_lines:
            raw_c_colors = _sample_field(color_field, mid_points)
            curve_scalars = np.where(
                np.isfinite(raw_c_colors), raw_c_colors, float(color_default)
            )
            if len(arrow_data) > 0:
                arrow_scalars = curve_scalars[arrow_curve_idx]

    streamlines: Any = []
    line_scalars: np.ndarray | None = (
        np.empty(0, dtype=np.float64) if use_multicolor_lines else None
    )
    line_widths: Any = None
    filled_polygons: Any = np.empty((0, 3, 2), dtype=np.float64)
    polygon_facecolors: Any = []
    polygon_edgecolors: Any = []
    polygon_linewidths: Any = []

    if n_valid > 0:
        if taper_eff:
            base_taper_lw = float(mean_lwd)
            lw_tail, lw_head = (
                (0.25 * base_taper_lw, 1.8 * base_taper_lw)
                if taper_lw_pair is None
                else taper_lw_pair
            )
            alpha_scale = 1.0 if alpha is None else float(alpha)
            metric_pts = (
                np.asarray(artist_transform.transform(shaft_points), dtype=np.float64)
                if len(shaft_points) > 0
                else None
            )
            taper_segs, seg_t = _compute_segment_arc_fractions(
                shaft_points, packed_curve_offsets, metric_points=metric_pts
            )
            seg_taper_lws = lw_tail + (lw_head - lw_tail) * seg_t
            seg_taper_alphas = (
                taper_alpha_pair[0] + (taper_alpha_pair[1] - taper_alpha_pair[0]) * seg_t
            ) * alpha_scale
        else:
            taper_segs = np.empty((0, 2, 2), dtype=np.float64)
            seg_taper_lws = np.empty(0, dtype=np.float64)
            seg_taper_alphas = np.empty(0, dtype=np.float64)

        if use_segment_colors:
            shaft_segments, seg_scalars, tip_scalars, seg_linewidths = (
                _artist_helpers._expand_curves_to_colored_segments(
                    shaft_points=shaft_points,
                    curve_offsets=packed_curve_offsets,
                    vertex_scalars=vertex_scalars,
                    color_default=color_default,
                    glyph_linewidths=curve_linewidths,
                )
            )
            if arrow_scalars is not None and len(arrow_scalars) > 0:
                arrow_scalars = np.where(
                    np.isfinite(arrow_scalars),
                    arrow_scalars,
                    tip_scalars[arrow_curve_idx],
                )
        else:
            shafts = _vector_engine._slice_packed_curves(
                shaft_points, packed_curve_offsets
            )

        arrow_verts = np.empty((0, 3, 2), dtype=np.float64)
        arrow_sources = np.empty(0, dtype=np.intp)
        arrow_scalars_kept = np.empty(0, dtype=np.float64)
        arrow_lwd_kept = (
            np.empty(0, dtype=np.float64) if arrow_lwd_values is not None else None
        )

        if len(arrow_disp) > 0 and not (taper_eff and (use_comet_head or style_norm == "comet")):
            if arrow_lwd_values is not None:
                head_lengths_px = np.maximum(
                    base_arrow_px
                    * (1.0 + 0.15 * np.maximum(0.0, arrow_lwd_values - 1.0)),
                    1.0,
                )
            else:
                head_lengths_px = np.full(
                    len(arrow_disp), arrow_length_px, dtype=np.float64
                )

            display_arrow_verts = np.asarray(
                _rs_build_streamline_arrow_geometry(
                    np.ascontiguousarray(arrow_disp, dtype=np.float64),
                    np.ascontiguousarray(head_lengths_px, dtype=np.float64),
                    arrowstyle,
                    float(half_angle_val),
                ),
                dtype=np.float64,
            )
            if (
                display_arrow_verts.ndim == 3
                and len(display_arrow_verts) > 0
                and display_arrow_verts.shape[1] >= 3
            ):
                n_verts = display_arrow_verts.shape[1]
                data_arrow_pts = _display_points_to_data(
                    artist_transform,
                    display_arrow_verts.reshape(-1, 2),
                    inverse_transform=artist_inverse_transform,
                    allow_partial=True,
                )
                if data_arrow_pts is not None:
                    data_arrow_verts = np.asarray(
                        data_arrow_pts, dtype=np.float64
                    ).reshape(-1, n_verts, 2)
                    finite_valid = np.isfinite(data_arrow_verts).all(axis=(1, 2))
                    if np.any(finite_valid):
                        arrow_verts = data_arrow_verts[finite_valid]
                        if bake_display_geometry and is_polar_axes:
                            arrow_verts = (
                                _vector_engine._unwrap_polar_arrow_vertices(
                                    arrow_verts,
                                    tip_index=1 if arrowstyle == "->" else 0,
                                )
                            )
                        arrow_sources = arrow_curve_idx[finite_valid]
                        if use_multicolor_lines and arrow_scalars is not None:
                            arrow_scalars_kept = arrow_scalars[finite_valid]
                        if arrow_lwd_values is not None:
                            arrow_lwd_kept = arrow_lwd_values[finite_valid]

        shaft_linewidths_arg = (
            curve_linewidths if line_width_field is not None else float(linewidth)
        )

        if taper_eff:
            streamlines = taper_segs
            line_widths = seg_taper_lws
            if use_segment_colors:
                line_scalars = seg_scalars
            if use_comet_head:
                # Streamlines are ordered upstream -> downstream, so each curve's last point is the head.
                tip_indices = packed_curve_offsets[1:] - 1
                tip_disp = np.asarray(
                    artist_transform.transform(shaft_points[tip_indices]),
                    dtype=np.float64,
                )
                head_radius_px = max(1.6, comet_head_size_val * max(lw_head, 0.5) * 0.55)
                comet_polys, keep_heads = _build_comet_head_polygons(
                    tip_disp,
                    head_radius_px,
                    artist_transform,
                    artist_inverse_transform,
                    is_polar_axes,
                    bake_display_geometry,
                )
                filled_polygons = comet_polys
                head_scalars_kept = (
                    tip_scalars[keep_heads]
                    if (use_multicolor_lines and use_segment_colors and len(tip_scalars) == len(keep_heads))
                    else np.empty(0, dtype=np.float64)
                )
                if use_multicolor_lines and len(comet_polys) > 0:
                    if norm is not None:
                        norm.autoscale_None(seg_scalars)
                    head_rgba = cmap(norm(head_scalars_kept))
                    head_rgba[:, 3] = taper_alpha_pair[1] * alpha_scale
                    polygon_facecolors = head_rgba
                    polygon_edgecolors = head_rgba
                else:
                    base_rgba = mcolors.to_rgba(color)
                    head_rgba_single = (
                        base_rgba[0],
                        base_rgba[1],
                        base_rgba[2],
                        taper_alpha_pair[1] * alpha_scale,
                    )
                    polygon_facecolors = [head_rgba_single] * len(comet_polys)
                    polygon_edgecolors = [head_rgba_single] * len(comet_polys)
                polygon_linewidths = [0.0] * len(comet_polys)
                arrow_scalars_kept = head_scalars_kept
        elif arrowstyle == "->":
            if use_segment_colors:
                streamlines, line_scalars, line_widths = (
                    _artist_helpers._assemble_colored_open_head_segments(
                        shaft_segments=shaft_segments,
                        seg_scalars=seg_scalars,
                        seg_linewidths=seg_linewidths,
                        tip_scalars=arrow_scalars_kept,
                        glyph_linewidths=arrow_lwd_kept,
                        head_segments=arrow_verts,
                        source_positions=np.arange(len(arrow_verts), dtype=np.intp),
                        use_linewidth_field=line_width_field is not None,
                    )
                )
            else:
                streamlines, line_scalars, line_widths = (
                    _artist_helpers._assemble_open_head_streamlines(
                        shafts=shafts,
                        shaft_colors=curve_scalars if use_multicolor_lines else None,
                        shaft_linewidths=shaft_linewidths_arg,
                        head_segments=arrow_verts,
                        source_positions=arrow_sources,
                        use_multicolor_lines=use_multicolor_lines,
                        use_linewidth_field=line_width_field is not None,
                        head_linewidths=arrow_lwd_kept,
                    )
                )
        else:
            filled_polygons = arrow_verts
            head_lw_source = (
                arrow_lwd_kept
                if arrow_lwd_kept is not None
                else (
                    np.empty(0, dtype=np.float64)
                    if line_width_field is not None
                    else float(linewidth)
                )
            )
            (
                streamlines,
                line_scalars,
                line_widths,
                polygon_facecolors,
                polygon_edgecolors,
                polygon_linewidths,
            ) = _artist_helpers._prepare_filled_head_artists_with_style(
                shafts=shaft_segments if use_segment_colors else shafts,
                shaft_colors=(
                    seg_scalars
                    if use_segment_colors
                    else (curve_scalars if use_multicolor_lines else None)
                ),
                shaft_linewidths=(
                    seg_linewidths if use_segment_colors else shaft_linewidths_arg
                ),
                filled_polygons=filled_polygons,
                polygon_sources=np.arange(len(filled_polygons), dtype=np.intp),
                head_scalars=arrow_scalars_kept,
                facecolor=facecolor,
                edgecolor=edgecolor,
                cmap=cmap,
                norm=norm,
                use_multicolor_lines=use_multicolor_lines,
                use_linewidth_field=line_width_field is not None,
                color=color,
                head_source_count=len(filled_polygons),
                head_linewidths=head_lw_source,
            )

    # Clear previous per-segment alpha before sync so update_scalarmappable() never broadcasts stale lengths.
    if taper_eff and existing_result is not None:
        existing_result.lines._alpha = None

    synced = _artist_helpers._sync_or_create_stream_artists(
        axes,
        existing_result=existing_result,
        streamlines=streamlines,
        line_scalars=line_scalars,
        line_widths=line_widths,
        filled_polygons=filled_polygons,
        polygon_facecolors=polygon_facecolors,
        polygon_edgecolors=polygon_edgecolors,
        polygon_linewidths=polygon_linewidths,
        use_multicolor_lines=use_multicolor_lines,
        use_filled_heads=use_filled_heads,
        use_linewidth_field=(line_width_field is not None or taper_eff),
        color=color,
        linewidth=linewidth,
        cmap=cmap,
        norm=norm,
        alpha=(None if taper_eff else alpha),
        facecolor=facecolor,
        edgecolor=edgecolor,
        zorder=zorder,
        rasterized=rasterized,
        artist_transform=artist_transform,
        resolved_zero_label=resolved_zero_label,
        has_vectors=(n_valid > 0),
        polygon_scalars=(
            arrow_scalars_kept
            if (use_filled_heads and use_multicolor_lines and n_valid > 0)
            else None
        ),
        polygon_alpha=(
            float(taper_alpha_pair[1] * alpha_scale)
            if (taper_eff and use_comet_head)
            else None
        ),
    )
    def _apply_taper_to_lc(line_coll: Any) -> None:
        if not taper_eff:
            return
        if n_valid > 0:
            line_coll._alpha = None
            if use_multicolor_lines:
                line_coll.set_alpha(seg_taper_alphas)
            else:
                base_rgba = np.asarray(mcolors.to_rgba(color), dtype=np.float64)
                seg_rgba = np.tile(base_rgba, (len(seg_taper_alphas), 1))
                seg_rgba[:, 3] = seg_taper_alphas
                line_coll.set_color(seg_rgba)
            line_coll.set_linewidth(seg_taper_lws)
        else:
            line_coll._alpha = None

    if synced is None:
        _apply_taper_to_lc(existing_result.lines)
        existing_result.resolution = resolution
        existing_result.max_magnitude = max_mag_for_result
        existing_result.min_magnitude = min_mag_bound
        return existing_result

    lc, arrows, zero_field_text = synced
    _apply_taper_to_lc(lc)
    result = StreamlinePlotSet(
        lc,
        arrows,
        resolution,
        magnitude,
        zorder,
        artist_transform,
        axes,
        linewidth,
        color,
        cmap,
        norm,
        arrowsize_val,
        arrowstyle,
        start_points,
        integration_direction,
        density=density,
        ncl_preset=ncl_preset,
        map_direction=effective_map_direction,
        interpolation=interpolation,
        cyclic=cyclic_x,
        rasterized=rasterized,
        max_magnitude=max_mag_for_result,
        min_magnitude=min_mag_bound,
        zero_field_text=zero_field_text,
    )

    if rebuild is None:
        rebuild = partial(
            _streamline_ncl_impl,
            axes,
            x_coords,
            y_coords,
            u=u_arr,
            v=v_arr,
            density=density,
            linewidth=linewidth,
            color=color,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            norm=norm,
            alpha=alpha,
            facecolor=facecolor,
            edgecolor=edgecolor,
            rasterized=rasterized,
            arrowsize=arrowsize_val,
            arrowstyle=arrowstyle,
            transform=transform,
            zorder=zorder,
            start_points=start_points,
            integration_direction=integration_direction,
            broken_streamlines=broken_streamlines,
            step_size=step_size,
            min_line_spacing=min_line_spacing,
            min_distance=min_distance,
            min_arrow_spacing=min_arrow_spacing,
            arrow_length=arrow_length,
            arrow_half_angle_rad=arrow_half_angle_rad,
            line_start_stride=line_start_stride,
            arrow_stride=arrow_stride_val,
            min_step_factor=min_step_factor_val,
            length_check_count=length_check_count_val,
            crossover_check_count=crossover_check_count_val,
            interpolation=interpolation,
            map_direction=effective_map_direction,
            ncl_preset=ncl_preset,
            min_magnitude=min_magnitude,
            max_magnitude=max_magnitude,
            cyclic=cyclic_x,
            polar=False,
            zero_field_label=zero_field_label,
            color_along_curve=color_along_curve,
            taper=taper_eff,
            style=style,
            taper_linewidth=taper_lw_pair,
            taper_alpha=taper_alpha_pair,
            comet_head=comet_head,
            comet_head_size=comet_head_size_val,
            regridded=regridded,
        )
    geometry = _artist_helpers._DynamicGeometry(result, transform, rebuild)
    for artist in (lc, *arrows):
        artist.geometry = geometry
    return result
