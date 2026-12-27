"""Internal scatter rendering helpers for display-space-thinned stippling."""

from __future__ import annotations

from typing import Any

import matplotlib.colors as mcolors
import numpy as np

from .._core.native import (
    _call_native_generate_cell_candidates,
    _call_native_generate_pattern_candidates,
    _call_native_thin_display_candidates_ordered,
    _call_native_thin_ncl_display_candidates,
)
from .._core.thinning import (
    _map_ncl_display_points_to_viewport,
    _resolve_ncl_min_distance_fraction,
)
from .._shared import coords as _coord_helpers
from .._shared.style import _is_bool_like, _resolve_scatter_aliases
from ..nclcurly_core import generate_cell_candidates as _generate_cell_candidates_native
from ..nclcurly_core import (
    generate_pattern_candidates as _generate_pattern_candidates_native,
)
from ..nclcurly_core import thin_display_candidates as _thin_display_candidates
from ..nclcurly_core import (
    thin_display_candidates_ordered as _thin_display_candidates_ordered,
)


def _resolve_spacing_fraction(
    *,
    density: Any,
    distance: float | None,
    grid_like: bool,
) -> float | None:
    """Resolve the viewport-space spacing threshold used for thinning."""
    if distance is not None:
        if _is_bool_like(distance):
            raise ValueError("distance must be a finite real number, not bool")
        return max(float(distance), 1e-6)
    if density is None:
        return _resolve_ncl_min_distance_fraction(1.0, None) if grid_like else None
    return _resolve_ncl_min_distance_fraction(density, None)


def _resolve_placement(
    placement: Any,
    *,
    cell_geometry: dict[str, np.ndarray] | None,
) -> str:
    """Resolve how gridded stipple candidates should be positioned."""
    placement_name = _normalize_placement_name(placement)
    if placement_name in {"cells", "pattern"} and cell_geometry is None:
        raise ValueError(
            f"placement={placement_name!r} requires gridded coordinates with inferable "
            "cell geometry"
        )

    return placement_name


def _normalize_placement_name(placement: Any, *, pattern: Any = None) -> str:
    """Normalize the requested candidate-placement mode."""
    if placement is None:
        placement_name = "auto"
    else:
        placement_name = str(placement).strip().lower()

    if placement_name not in {"auto", "points", "cells", "pattern"}:
        raise ValueError(
            "placement must be one of 'auto', 'points', 'cells', or 'pattern'"
        )

    if placement_name == "auto":
        # NCL polymarker/scatter primitives draw the supplied marker
        # coordinates directly unless the caller explicitly requests a pattern.
        return "pattern" if pattern is not None else "points"

    if placement_name == "points" and pattern is not None:
        raise ValueError("pattern cannot be used with placement='points'")

    if placement_name == "cells" and pattern is not None:
        return "pattern"

    return placement_name


def _normalize_pattern_name(pattern: Any, *, placement: str) -> str | None:
    """Normalize the requested display-space pattern mode."""
    if placement != "pattern":
        if pattern is not None:
            raise ValueError(
                "pattern requires placement='pattern' or 'cells'"
            )
        return None
    if pattern is None:
        return "hex"
    name = str(pattern).strip().lower()
    if name in {"hex", "hexagonal"}:
        return "hex"
    if name in {"ncl", "sfnorm"}:
        return "ncl"
    if name in {"poisson", "blue_noise", "blue-noise"}:
        return "poisson"
    raise ValueError(
        "pattern must be one of 'hex', 'ncl', 'poisson', or 'blue_noise'"
    )


def _normalize_thin_method(thin_method: Any, *, placement: str) -> str:
    """Normalize the requested discrete point-thinning strategy."""
    if placement == "pattern":
        if thin_method is not None:
            raise ValueError("thin_method cannot be used with placement='pattern'")
        return "greedy"
    if thin_method is None:
        return "greedy"
    name = str(thin_method).strip().lower()
    if name == "greedy":
        return "greedy"
    if name in {"hexbin", "hex_bin", "hex-bin"}:
        return "hexbin"
    if name in {"poisson", "blue_noise", "blue-noise"}:
        return "poisson"
    raise ValueError("thin_method must be one of 'greedy', 'hexbin', or 'poisson'")


def _validate_angle(angle: Any, *, placement: str) -> float | None:
    """Validate optional pattern rotation angle in degrees."""
    if angle is None:
        return None
    if placement != "pattern":
        raise ValueError("angle requires placement='pattern' or an explicit pattern")
    if _is_bool_like(angle):
        raise ValueError("angle must be a finite real number")
    angle_val = float(angle)
    if not np.isfinite(angle_val):
        raise ValueError("angle must be a finite real number")
    return angle_val


_MAX_U64_SEED = (1 << 64) - 1


def _validate_seed(seed: Any) -> int | None:
    """Validate optional non-negative 64-bit integer seed."""
    if seed is None:
        return None
    if _is_bool_like(seed) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be a non-negative integer")
    seed_val = int(seed)
    if seed_val < 0 or seed_val > _MAX_U64_SEED:
        raise ValueError("seed must be an integer in [0, 2**64 - 1]")
    return seed_val


def _extract_priority_values(
    priority: Any,
    *,
    candidate_shape: tuple[int, ...],
    source_indices: np.ndarray,
    target_dims: tuple[Any, ...] | None,
) -> np.ndarray | None:
    """Align an optional per-point priority field with ``source_indices``."""
    if priority is None:
        return None
    if isinstance(priority, str) or np.isscalar(priority):
        raise ValueError("priority must be an array-like matching candidate shape")

    aligned = _coord_helpers._transpose_dataarray_if_possible(priority, target_dims)
    raw = aligned.data if _coord_helpers._is_xarray_dataarray(aligned) else aligned

    array = _coord_helpers._filled_float_array(raw)
    full_count = int(np.prod(candidate_shape))
    source_count = int(source_indices.size)

    if array.shape == candidate_shape:
        return np.ravel(array)[source_indices]
    if array.ndim == 1 and array.size == full_count:
        return array[source_indices]
    if source_count != full_count and array.ndim == 1 and array.size == source_count:
        return array
    raise ValueError(
        f"priority shape {array.shape} must match candidate shape {candidate_shape}, "
        f"flattened length {full_count}, or selected count {source_count}"
    )


def _as_1d_axis(values: Any) -> tuple[np.ndarray, str | None] | None:
    """Return a 1D numeric axis and optional DataArray dimension name."""
    data_array = _coord_helpers._maybe_squeezed_dataarray(values)
    if data_array is not None:
        if data_array.ndim != 1:
            return None
        return _coord_helpers._filled_float_array(data_array.data), data_array.dims[0]

    axis = _coord_helpers._filled_float_array(values)
    if axis.ndim != 1:
        return None
    return axis, None


def _field_implies_grid(
    value: Any,
    *,
    grid_shape: tuple[int, int],
    target_dims: tuple[Any, ...] | None,
) -> bool:
    """Return whether a companion field requests 1D axes as a rectilinear grid."""
    if value is None:
        return False
    try:
        array = _coord_helpers._normalized_field_array(value, target_dims=target_dims)
    except ValueError:
        return False
    return array.ndim == 2 and array.shape == grid_shape


def _datalim_bounds_points(
    ax: Any,
    x_values: np.ndarray,
    y_values: np.ndarray,
) -> np.ndarray:
    """Return a minimal 2-point (or 3-point for log scales) bbox for ``update_datalim``."""
    xmin = float(np.min(x_values))
    xmax = float(np.max(x_values))
    ymin = float(np.min(y_values))
    ymax = float(np.max(y_values))
    if (xmin <= 0.0 and ax.get_xscale() != "linear") or (
        ymin <= 0.0 and ax.get_yscale() != "linear"
    ):
        pos_x = x_values[x_values > 0.0]
        pos_y = y_values[y_values > 0.0]
        minpos_x = float(np.min(pos_x)) if pos_x.size else xmax
        minpos_y = float(np.min(pos_y)) if pos_y.size else ymax
        return np.array(
            [[xmin, ymin], [minpos_x, minpos_y], [xmax, ymax]],
            dtype=float,
        )
    return np.array([[xmin, ymin], [xmax, ymax]], dtype=float)


def _prepare_1d_grid_candidates(
    x: Any,
    y: Any,
    *,
    reference_fields: tuple[Any, ...],
    where: Any,
    mask: Any,
    resolved_placement: str,
    geographic: bool = False,
) -> dict[str, Any] | None:
    """Prepare selected points from 1D rectilinear axes without a full meshgrid."""
    x_axis_info = _as_1d_axis(x)
    y_axis_info = _as_1d_axis(y)
    if x_axis_info is None or y_axis_info is None:
        return None

    x_axis, x_dim = x_axis_info
    y_axis, y_dim = y_axis_info
    target_dims = (y_dim, x_dim) if x_dim is not None and y_dim is not None else None
    candidate_shape = (int(y_axis.size), int(x_axis.size))
    grid_like = (
        x_axis.size != y_axis.size
        or (target_dims is not None and target_dims[0] != target_dims[1])
        or any(
            _field_implies_grid(
                field,
                grid_shape=candidate_shape,
                target_dims=target_dims,
            )
            for field in reference_fields
        )
    )
    if not grid_like:
        return None

    selection = _coord_helpers._normalize_selection_mask(
        where=where,
        mask=mask,
        candidate_shape=candidate_shape,
        target_dims=target_dims,
    )
    x_finite = np.isfinite(x_axis)
    y_finite = np.isfinite(y_axis)
    if not np.all(x_finite) or not np.all(y_finite):
        selection = selection & y_finite[:, np.newaxis] & x_finite[np.newaxis, :]

    iy, ix = np.nonzero(selection)
    n_selected = int(iy.size)
    if n_selected == 0:
        source_indices = np.empty(0, dtype=np.intp)
        source_points = np.empty((0, 2), dtype=float)
    else:
        source_indices = iy * int(x_axis.size) + ix
        source_points = np.empty((n_selected, 2), dtype=float)
        source_points[:, 0] = x_axis[ix]
        source_points[:, 1] = y_axis[iy]

    cell_geometry = (
        _coord_helpers._scatter_cell_geometry(
            x_axis,
            y_axis,
            geographic=geographic,
        )
        if resolved_placement in {"cells", "pattern"}
        else None
    )
    return {
        "candidate_shape": candidate_shape,
        "grid_like": True,
        "target_dims": target_dims,
        "cell_geometry": cell_geometry,
        "source_indices": source_indices,
        "source_points": source_points,
    }


def _subset_scatter_value(
    value: Any,
    *,
    candidate_shape: tuple[int, ...],
    source_indices: np.ndarray,
    candidate_source_positions: np.ndarray,
    retained_indices: np.ndarray,
    target_dims: tuple[Any, ...] | None,
    key: str | None = None,
) -> Any:
    """Subset one scatter style argument to the points that survive thinning.

    Matplotlib accepts many array-like scatter kwargs such as ``s``, ``c``,
    ``linewidths``, and similar per-point arrays. This helper keeps those
    arrays aligned with the retained coordinates regardless of whether the
    original data was supplied:

    - on the full 2D grid,
    - already flattened to the full candidate count,
    - or already pre-filtered to the masked candidate count.
    """
    if value is None or isinstance(value, str) or np.isscalar(value):
        return value

    if (
        key in {"color", "facecolor", "edgecolor", "facecolors", "edgecolors", "c"}
        and not isinstance(value, np.ndarray)
        and mcolors.is_color_like(value)
    ):
        return value

    try:
        array = _coord_helpers._normalized_field_array(value, target_dims=target_dims)
    except ValueError:
        return value

    full_count = int(np.prod(candidate_shape))
    source_count = int(source_indices.size)
    generated_count = int(candidate_source_positions.size)

    if (
        array.ndim == 3
        and len(candidate_shape) == 2
        and array.shape[:2] == candidate_shape
        and array.shape[2] in (3, 4)
    ):
        source_values = array.reshape(-1, array.shape[2])[source_indices]
        return source_values[candidate_source_positions][retained_indices]

    if array.shape == candidate_shape:
        source_values = np.ravel(array)[source_indices]
        return source_values[candidate_source_positions][retained_indices]

    if array.ndim >= 1 and len(array) == full_count:
        source_values = np.asarray(array)[source_indices]
        return source_values[candidate_source_positions][retained_indices]

    if source_count != full_count and array.ndim >= 1 and len(array) == source_count:
        return np.asarray(array)[candidate_source_positions][retained_indices]

    if (
        generated_count != source_count
        and array.ndim >= 1
        and len(array) == generated_count
    ):
        return np.asarray(array)[retained_indices]

    return value


def _subset_scatter_kwargs(
    kwargs: dict[str, Any],
    *,
    candidate_shape: tuple[int, ...],
    source_indices: np.ndarray,
    candidate_source_positions: np.ndarray,
    retained_indices: np.ndarray,
    target_dims: tuple[Any, ...] | None,
) -> dict[str, Any]:
    """Subset all array-like scatter kwargs together with the retained points."""
    return {
        key: _subset_scatter_value(
            value,
            candidate_shape=candidate_shape,
            source_indices=source_indices,
            candidate_source_positions=candidate_source_positions,
            retained_indices=retained_indices,
            target_dims=target_dims,
            key=key,
        )
        for key, value in kwargs.items()
    }


def _extract_selected_cell_corners(
    *,
    source_indices: np.ndarray,
    candidate_shape: tuple[int, ...],
    cell_geometry: dict[str, np.ndarray],
) -> np.ndarray:
    """Return ``(N, 4, 2)`` data-space quad corners for selected grid cells."""
    n_cells = int(source_indices.size)
    iy, ix = np.unravel_index(source_indices, candidate_shape)
    kind = str(np.asarray(cell_geometry["kind"]).item())
    corners = np.empty((n_cells, 4, 2), dtype=float)
    if kind == "rectilinear":
        x_edges = np.asarray(cell_geometry["x_edges"], dtype=float)
        y_edges = np.asarray(cell_geometry["y_edges"], dtype=float)
        x0 = x_edges[ix]
        x1 = x_edges[ix + 1]
        y0 = y_edges[iy]
        y1 = y_edges[iy + 1]
        corners[:, 0, 0] = x0
        corners[:, 0, 1] = y0
        corners[:, 1, 0] = x1
        corners[:, 1, 1] = y0
        corners[:, 2, 0] = x1
        corners[:, 2, 1] = y1
        corners[:, 3, 0] = x0
        corners[:, 3, 1] = y1
    elif kind == "curvilinear":
        x_corners = np.asarray(cell_geometry["x_corners"], dtype=float)
        y_corners = np.asarray(cell_geometry["y_corners"], dtype=float)
        iy1 = iy + 1
        ix1 = ix + 1
        corners[:, 0, 0] = x_corners[iy, ix]
        corners[:, 0, 1] = y_corners[iy, ix]
        corners[:, 1, 0] = x_corners[iy, ix1]
        corners[:, 1, 1] = y_corners[iy, ix1]
        corners[:, 2, 0] = x_corners[iy1, ix1]
        corners[:, 2, 1] = y_corners[iy1, ix1]
        corners[:, 3, 0] = x_corners[iy1, ix]
        corners[:, 3, 1] = y_corners[iy1, ix]
    else:
        raise ValueError(f"Unsupported cell geometry kind {kind!r}")
    return corners


def _prepare_cell_display_corners(
    *,
    transform: Any,
    source_points: np.ndarray,
    source_indices: np.ndarray,
    candidate_shape: tuple[int, ...],
    cell_geometry: dict[str, np.ndarray],
    spacing_fraction: float | None,
) -> tuple[np.ndarray, np.ndarray, float] | tuple[None, np.ndarray, np.ndarray]:
    """Return ``(corners, display_corners, spacing)`` or fallback sentinel on empty/error."""
    if source_indices.size == 0:
        return None, np.empty((0, 2), dtype=float), np.empty(0, dtype=int)

    n_cells = int(source_indices.size)
    corners = _extract_selected_cell_corners(
        source_indices=source_indices,
        candidate_shape=candidate_shape,
        cell_geometry=cell_geometry,
    )
    corner_points = corners.reshape(-1, 2)
    try:
        display_corners = np.asarray(transform.transform(corner_points), dtype=float)
    except Exception:
        return None, source_points.copy(), np.arange(n_cells, dtype=int)

    display_corners = display_corners.reshape(n_cells, 4, 2)
    spacing = max(
        float(spacing_fraction if spacing_fraction is not None else 0.03), 1e-6
    )
    return corners, display_corners, spacing


def _generate_cell_candidates(
    *,
    ax,
    transform: Any,
    source_points: np.ndarray,
    source_indices: np.ndarray,
    candidate_shape: tuple[int, ...],
    cell_geometry: dict[str, np.ndarray],
    spacing_fraction: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand selected cells into interior stipple candidates.

    NCL contour stippling behaves more like a fill pattern than a simple
    polymarker-on-node pass. To approximate that behavior while staying inside
    Matplotlib ``Axes.scatter(...)``, we first populate each selected cell with
    a small regular interior lattice and then run the usual display-space
    thinning pass on those candidates.
    """
    corners, display_or_pts, spacing_or_pos = _prepare_cell_display_corners(
        transform=transform,
        source_points=source_points,
        source_indices=source_indices,
        candidate_shape=candidate_shape,
        cell_geometry=cell_geometry,
        spacing_fraction=spacing_fraction,
    )
    if corners is None:
        return display_or_pts, spacing_or_pos

    n_cells = int(source_indices.size)
    mapped_corners = _map_ncl_display_points_to_viewport(
        display_or_pts.reshape(-1, 2),
        ax.bbox,
        isotropic=True,
    ).reshape(n_cells, 4, 2)
    return _call_native_generate_cell_candidates(
        _generate_cell_candidates_native,
        corners,
        mapped_corners,
        source_points,
        spacing_or_pos,
    )


def _generate_pattern_candidates(
    *,
    ax,
    transform: Any,
    source_points: np.ndarray,
    source_indices: np.ndarray,
    candidate_shape: tuple[int, ...],
    cell_geometry: dict[str, np.ndarray],
    spacing_fraction: float | None,
    pattern: str,
    angle: float | None,
    seed: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate global isotropic pattern dots clipped against selected cell quads."""
    corners, display_or_pts, spacing_or_pos = _prepare_cell_display_corners(
        transform=transform,
        source_points=source_points,
        source_indices=source_indices,
        candidate_shape=candidate_shape,
        cell_geometry=cell_geometry,
        spacing_fraction=spacing_fraction,
    )
    if corners is None:
        return display_or_pts, spacing_or_pos

    return _call_native_generate_pattern_candidates(
        _generate_pattern_candidates_native,
        corners,
        display_or_pts,
        ax.bbox,
        spacing_or_pos,
        pattern=pattern,
        angle=angle,
        seed=seed,
    )


def _scatter_impl(
    ax,
    x: Any,
    y: Any,
    s: Any = None,
    c: Any = None,
    *,
    where: Any = None,
    mask: Any = None,
    density: Any = None,
    distance: float | None = None,
    min_distance: float | None = None,
    placement: Any = "auto",
    pattern: Any = None,
    angle: float | None = None,
    thin_method: Any = None,
    priority: Any = None,
    seed: int | None = None,
    transform: Any = None,
    zorder: float | None = None,
    **kwargs: Any,
):
    """Render scatter points after optional NCL-style display-space thinning."""

    c, kwargs = _resolve_scatter_aliases(c, kwargs)

    if transform is None:
        transform = ax.transData
    if distance is not None and min_distance is not None:
        raise TypeError("Use only one of 'distance' or 'min_distance'")
    if distance is None:
        distance = min_distance

    resolved_placement = _normalize_placement_name(placement, pattern=pattern)
    resolved_pattern = _normalize_pattern_name(pattern, placement=resolved_placement)
    resolved_thin_method = _normalize_thin_method(
        thin_method, placement=resolved_placement
    )
    resolved_angle = _validate_angle(angle, placement=resolved_placement)
    resolved_seed = _validate_seed(seed)
    if resolved_placement == "pattern" and priority is not None:
        raise ValueError("priority cannot be used with placement='pattern'")

    geographic = _coord_helpers._is_geographic_transform(ax, transform)
    reference_fields = (where, mask, priority, s, c, *tuple(kwargs.values()))
    grid_state = _prepare_1d_grid_candidates(
        x,
        y,
        reference_fields=reference_fields,
        where=where,
        mask=mask,
        resolved_placement=resolved_placement,
        geographic=geographic,
    )
    if grid_state is None:
        x_values, y_values, candidate_shape, grid_like, target_dims = (
            _coord_helpers._normalize_coordinates(
                x,
                y,
                reference_fields=reference_fields,
            )
        )
        selection = _coord_helpers._normalize_selection_mask(
            where=where,
            mask=mask,
            candidate_shape=candidate_shape,
            target_dims=target_dims,
        )
        cell_geometry = (
            _coord_helpers._scatter_cell_geometry(
                x_values,
                y_values,
                geographic=geographic,
            )
            if resolved_placement in {"cells", "pattern"} and grid_like
            else None
        )

        x_flat = np.ravel(np.asarray(x_values, dtype=float))
        y_flat = np.ravel(np.asarray(y_values, dtype=float))
        source_valid = selection.ravel() & np.isfinite(x_flat) & np.isfinite(y_flat)
        source_indices = np.flatnonzero(source_valid)
        n_selected = int(source_indices.size)
        if n_selected == 0:
            source_points = np.empty((0, 2), dtype=float)
        else:
            source_points = np.empty((n_selected, 2), dtype=float)
            source_points[:, 0] = x_flat[source_indices]
            source_points[:, 1] = y_flat[source_indices]
    else:
        candidate_shape = grid_state["candidate_shape"]
        grid_like = grid_state["grid_like"]
        target_dims = grid_state["target_dims"]
        cell_geometry = grid_state["cell_geometry"]
        source_indices = grid_state["source_indices"]
        source_points = grid_state["source_points"]

    resolved_placement = _resolve_placement(
        resolved_placement,
        cell_geometry=cell_geometry,
    )
    priority_source = _extract_priority_values(
        priority,
        candidate_shape=candidate_shape,
        source_indices=source_indices,
        target_dims=target_dims,
    )

    if source_indices.size == 0:
        empty_indices = np.empty(0, dtype=int)
        empty_s = _subset_scatter_value(
            s,
            candidate_shape=candidate_shape,
            source_indices=empty_indices,
            candidate_source_positions=empty_indices,
            retained_indices=empty_indices,
            target_dims=target_dims,
        )
        empty_c = _subset_scatter_value(
            c,
            candidate_shape=candidate_shape,
            source_indices=empty_indices,
            candidate_source_positions=empty_indices,
            retained_indices=empty_indices,
            target_dims=target_dims,
            key="c",
        )
        plot_kwargs = _subset_scatter_kwargs(
            kwargs,
            candidate_shape=candidate_shape,
            source_indices=empty_indices,
            candidate_source_positions=empty_indices,
            retained_indices=empty_indices,
            target_dims=target_dims,
        )
        if zorder is not None:
            plot_kwargs["zorder"] = zorder
        return ax.scatter(
            np.empty(0, dtype=float),
            np.empty(0, dtype=float),
            s=empty_s,
            c=empty_c,
            transform=transform,
            **plot_kwargs,
        )

    spacing_fraction = _resolve_spacing_fraction(
        density=density,
        distance=distance,
        grid_like=grid_like,
    )
    if transform is ax.transData:
        if resolved_placement in {"cells", "pattern"} and cell_geometry is not None:
            kind = str(np.asarray(cell_geometry["kind"]).item())
            if kind == "rectilinear":
                x_edges = np.asarray(cell_geometry["x_edges"], dtype=float)
                y_edges = np.asarray(cell_geometry["y_edges"], dtype=float)
                x_finite_edges = x_edges[np.isfinite(x_edges)]
                y_finite_edges = y_edges[np.isfinite(y_edges)]
                if x_finite_edges.size > 0 and y_finite_edges.size > 0:
                    ax.update_datalim(
                        _datalim_bounds_points(ax, x_finite_edges, y_finite_edges)
                    )
                    ax.autoscale_view()
            else:
                x_corners = np.asarray(cell_geometry["x_corners"], dtype=float)
                y_corners = np.asarray(cell_geometry["y_corners"], dtype=float)
                finite_corners = np.isfinite(x_corners) & np.isfinite(y_corners)
                if np.all(finite_corners):
                    ax.update_datalim(_datalim_bounds_points(ax, x_corners, y_corners))
                    ax.autoscale_view()
                elif np.any(finite_corners):
                    ax.update_datalim(
                        _datalim_bounds_points(
                            ax,
                            x_corners[finite_corners],
                            y_corners[finite_corners],
                        )
                    )
                    ax.autoscale_view()
        else:
            ax.update_datalim(
                _datalim_bounds_points(ax, source_points[:, 0], source_points[:, 1])
            )
            ax.autoscale_view()

    # Resolve equal-aspect and Cartopy GeoAxes box shrinkage before reading ax.bbox
    # or transforming coordinates so pre-draw calls match post-draw aspect ratios.
    apply_aspect = getattr(ax, "apply_aspect", None)
    if callable(apply_aspect):
        apply_aspect()

    if resolved_placement == "pattern" and cell_geometry is not None:
        candidate_points, candidate_source_positions = _generate_pattern_candidates(
            ax=ax,
            transform=transform,
            source_points=source_points,
            source_indices=source_indices,
            candidate_shape=candidate_shape,
            cell_geometry=cell_geometry,
            spacing_fraction=spacing_fraction,
            pattern=resolved_pattern or "hex",
            angle=resolved_angle,
            seed=resolved_seed,
        )
        retained_indices = np.arange(candidate_points.shape[0], dtype=int)
    else:
        if resolved_placement == "cells" and cell_geometry is not None:
            candidate_points, candidate_source_positions = _generate_cell_candidates(
                ax=ax,
                transform=transform,
                source_points=source_points,
                source_indices=source_indices,
                candidate_shape=candidate_shape,
                cell_geometry=cell_geometry,
                spacing_fraction=spacing_fraction,
            )
        else:
            candidate_points = source_points
            candidate_source_positions = np.arange(source_indices.size, dtype=int)

        display_points = np.asarray(transform.transform(candidate_points), dtype=float)
        display_valid = np.isfinite(display_points).all(axis=1)

        if not np.all(display_valid):
            candidate_points = candidate_points[display_valid]
            candidate_source_positions = candidate_source_positions[display_valid]
            display_points = display_points[display_valid]

        if spacing_fraction is None or candidate_points.shape[0] <= 1:
            retained_indices = np.arange(candidate_points.shape[0], dtype=int)
        elif resolved_thin_method == "greedy" and priority_source is None:
            retained_indices = np.asarray(
                _call_native_thin_ncl_display_candidates(
                    _thin_display_candidates,
                    display_points,
                    ax.bbox,
                    spacing_fraction,
                ),
                dtype=int,
            )
        else:
            candidate_priority = (
                None
                if priority_source is None
                else priority_source[candidate_source_positions]
            )
            retained_indices = np.asarray(
                _call_native_thin_display_candidates_ordered(
                    _thin_display_candidates_ordered,
                    display_points,
                    ax.bbox,
                    spacing_fraction,
                    method=resolved_thin_method,
                    priority=candidate_priority,
                    seed=resolved_seed,
                    isotropic=True,
                ),
                dtype=int,
            )

    s_selected = _subset_scatter_value(
        s,
        candidate_shape=candidate_shape,
        source_indices=source_indices,
        candidate_source_positions=candidate_source_positions,
        retained_indices=retained_indices,
        target_dims=target_dims,
    )
    c_selected = _subset_scatter_value(
        c,
        candidate_shape=candidate_shape,
        source_indices=source_indices,
        candidate_source_positions=candidate_source_positions,
        retained_indices=retained_indices,
        target_dims=target_dims,
        key="c",
    )
    plot_kwargs = _subset_scatter_kwargs(
        kwargs,
        candidate_shape=candidate_shape,
        source_indices=source_indices,
        candidate_source_positions=candidate_source_positions,
        retained_indices=retained_indices,
        target_dims=target_dims,
    )
    if zorder is not None:
        plot_kwargs["zorder"] = zorder

    retained_points = candidate_points[retained_indices]
    return ax.scatter(
        retained_points[:, 0],
        retained_points[:, 1],
        s=s_selected,
        c=c_selected,
        transform=transform,
        **plot_kwargs,
    )
