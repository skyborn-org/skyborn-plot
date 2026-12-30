"""Arrowed-contour rendering helpers."""

from __future__ import annotations

import math
import types
from collections import deque
from collections.abc import Iterable
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.collections import Collection, LineCollection, PolyCollection
from matplotlib.path import Path

from .._plot_rs import contour_arrows as _plot_rs_contour_arrows
from .._shared.style import _is_bool_like
from ..contour_core import (
    build_swept_arrow_segments as _native_build_swept_arrow_segments,
)

# Import C-accelerated / Rust-accelerated functions
from .contour_arrows_core import (
    build_filled_arrow_triangles as _native_build_filled_arrow_triangles,
)
from .contour_arrows_core import (
    build_line_arrow_segments as _native_build_line_arrow_segments,
)
from .contour_arrows_core import point_at_distance as _point_at_distance_c
from .contour_arrows_core import (
    select_arrow_end_distances as _select_arrow_end_distances_c,
)

# Optional batched Rust kernels (available in newer _plot_rs builds; None on v0.2.1)
_native_stitch_display_contour_subpaths = getattr(
    _plot_rs_contour_arrows, "stitch_display_contour_subpaths", None
)
_native_build_contour_arrows_batch = getattr(_plot_rs_contour_arrows, "build_contour_arrows_batch", None)
_native_select_contour_label_anchors_batch = getattr(
    _plot_rs_contour_arrows, "select_contour_label_anchors_batch", None
)


_PROJECTED_SUBPATH_STITCH_TOL_PX = 1e-2
_MIN_PROJECTED_SUBPATH_LENGTH_PX = 0.5
_PROJECTED_BATCH_MAX_VERTICES = 65536
_CLOSED_PATH_ATOL = 1e-8
_CLOSED_PATH_RTOL = 1e-5
_ENDPOINT_TANGENT_MIN_NORM = 1e-9
_CELL_PADDING_REL = 1e-9
_CYCLIC_STITCH_MIN_TANGENT_DOT = 0.5
_PROJECTED_WRAP_TOL_DEG = 1e-4
_PROJECTED_WRAP_SHIFT_TOL_DEG = 1e-3
_PROJECTED_PROBE_BASE_MAX = 1e-3
_PROJECTED_PROBE_DEFAULT_STEP = 1e-4
_PROJECTED_PROBE_REL_STEP = 1e-6
_PROJECTED_PROBE_MIN_STEP = 1e-9
_PROJECTED_PROBE_SEAM_JUMP_PX = 50.0
_SPATIAL_CELL_MIN_F64 = -9223372036854774784.0
_SPATIAL_CELL_MAX_F64 = 9223372036854774784.0
_SPATIAL_CELL_MIN_I64 = -(1 << 63) + 2
_SPATIAL_CELL_MAX_I64 = (1 << 63) - 3
_LABEL_CANDIDATE_UNIT = np.linspace(0.0, 1.0, 200)
_MONOTONIC_AXES_SCALES = frozenset({"linear", "log", "symlog", "logit", "asinh"})
_INCOMING_TANGENT_PROBE_FRACTION = 0.25
_DEFAULT_MIN_PATH_ARROW_RATIO = 6.0


def _validate_positive_int(value: Any, name: str) -> int:
    if _is_bool_like(value):
        raise ValueError(f"{name} must be at least 1, not bool")
    integer = int(value)
    if integer < 1:
        raise ValueError(f"{name} must be at least 1")
    return integer


def _validate_positive_float(value: Any, name: str) -> float:
    if _is_bool_like(value):
        raise ValueError(f"{name} must be positive, not bool")
    scalar = float(value)
    if not np.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _validate_non_negative_float(value: Any, name: str) -> float:
    if _is_bool_like(value):
        raise ValueError(f"{name} must be non-negative, not bool")
    scalar = float(value)
    if not np.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return scalar


def _validate_contour_direction(value: Any, name: str) -> str:
    direction = str(value).lower()
    if direction not in {"clockwise", "counterclockwise"}:
        raise ValueError(f"{name} must be 'clockwise' or 'counterclockwise'")
    return direction


def _copy_line_collection_properties(source: Any, target: Collection) -> None:
    if hasattr(source, "get_alpha"):
        alpha = source.get_alpha()
        if alpha is not None:
            target.set_alpha(alpha)
    if hasattr(source, "get_antialiaseds"):
        antialiaseds = source.get_antialiaseds()
        if len(antialiaseds):
            target.set_antialiased([antialiaseds[0]])
    elif hasattr(source, "get_antialiased"):
        antialiased = source.get_antialiased()
        if len(antialiased):
            target.set_antialiased([antialiased[0]])
    if hasattr(source, "get_clip_on"):
        target.set_clip_on(source.get_clip_on())
    if hasattr(source, "get_clip_box"):
        target.set_clip_box(source.get_clip_box())
    if hasattr(source, "get_clip_path"):
        clip_path = source.get_clip_path()
        if clip_path is not None:
            target.set_clip_path(clip_path)
    if hasattr(source, "get_path_effects"):
        target.set_path_effects(source.get_path_effects())
    if hasattr(source, "get_rasterized"):
        target.set_rasterized(source.get_rasterized())


def _line_collection_linestyle_from_contour(linestyle: Any, linewidth: Any) -> Any:
    if not (isinstance(linestyle, tuple) and len(linestyle) == 2 and linestyle[1] is not None):
        return linestyle

    linewidth_value = float(np.asarray(linewidth).reshape(-1)[0])
    if linewidth_value <= 0.0:
        return linestyle

    offset, dashes = linestyle
    scaled_offset = 0.0 if offset is None else float(offset) / linewidth_value
    return (
        scaled_offset,
        [float(dash) / linewidth_value for dash in dashes],
    )


def _signed_area(vertices: np.ndarray) -> float:
    if len(vertices) < 3:
        return 0.0
    x = vertices[:, 0]
    y = vertices[:, 1]
    area = 0.5 * (np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]) + (x[-1] * y[0] - x[0] * y[-1]))
    return float(area) if np.isfinite(area) else 0.0


def _is_closed_path(vertices: np.ndarray) -> bool:
    if len(vertices) < 3:
        return False
    return _is_closed_endpoints(
        float(vertices[0, 0]),
        float(vertices[0, 1]),
        float(vertices[-1, 0]),
        float(vertices[-1, 1]),
        len(vertices),
    )


def _uses_projected_paths(transform: Any, ax: Any) -> bool:
    """Return True when ``transform`` is a non-linear projected transform."""
    axes_transform = getattr(ax, "transData", None)
    if axes_transform is None or transform == axes_transform:
        return False
    if getattr(transform, "is_affine", False):
        return False
    return hasattr(transform, "transform_path")


def _split_finite_runs(vertices: np.ndarray) -> list[np.ndarray]:
    """Split a ``(N, 2)`` array into contiguous finite runs with at least 2 points."""
    arr = np.asarray(vertices, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return []
    arr = arr[:, :2]
    finite = np.all(np.isfinite(arr), axis=1)
    if bool(np.all(finite)):
        return [arr]
    bad_indices = np.flatnonzero(~finite)
    starts = np.concatenate(([0], bad_indices + 1))
    ends = np.concatenate((bad_indices, [arr.shape[0]]))
    return [arr[start:end] for start, end in zip(starts, ends) if end - start >= 2]


def _stitch_contiguous_display_subpaths(
    polys: Iterable[np.ndarray],
    tol: float = _PROJECTED_SUBPATH_STITCH_TOL_PX,
    min_length: float = _MIN_PROJECTED_SUBPATH_LENGTH_PX,
) -> list[np.ndarray]:
    """Stitch contiguous sub-paths and filter non-finite or degenerate pieces."""
    chunks: list[np.ndarray] = []
    for raw in polys:
        chunks.extend(_split_finite_runs(raw))
    if not chunks:
        return []

    stitched: list[np.ndarray] = []
    for chunk in chunks:
        if stitched:
            gap = float(
                np.hypot(
                    chunk[0, 0] - stitched[-1][-1, 0],
                    chunk[0, 1] - stitched[-1][-1, 1],
                )
            )
            if gap <= tol:
                if chunk.shape[0] > 1:
                    stitched[-1] = np.vstack((stitched[-1], chunk[1:]))
                continue
        stitched.append(chunk)

    if len(stitched) >= 2:
        wrap_gap = float(
            np.hypot(
                stitched[-1][-1, 0] - stitched[0][0, 0],
                stitched[-1][-1, 1] - stitched[0][0, 1],
            )
        )
        if wrap_gap <= tol:
            stitched[0] = np.vstack((stitched[-1], stitched[0][1:]))
            stitched.pop()

    valid: list[np.ndarray] = []
    for subpath in stitched:
        length = _segment_total_length(subpath)
        if np.isfinite(length) and length > min_length:
            valid.append(np.ascontiguousarray(subpath, dtype=float))
    return valid


def _unit_endpoint_tangent(vertices: np.ndarray, *, at_end: bool) -> np.ndarray | None:
    """Return unit forward tangent at either the start or end of ``vertices``."""
    if vertices.shape[0] < 2:
        return None
    tangent = _unit_endpoint_tangent_chunks([vertices], at_end=at_end)
    if tangent is None:
        return None
    return np.array(tangent, dtype=float)


def _clamp_floor_to_i64(value: float) -> int:
    """Mirror Rust ``clamp_f64_to_i64(value.floor())`` across all finite and extreme doubles."""
    if not math.isfinite(value):
        return 0
    if value < _SPATIAL_CELL_MIN_F64:
        return _SPATIAL_CELL_MIN_I64
    if value > _SPATIAL_CELL_MAX_F64:
        return _SPATIAL_CELL_MAX_I64
    return math.floor(value)


def _spatial_cell_key(x: float, y: float, cell_size: float) -> tuple[int, int] | None:
    """Return clamped 2D integer grid cell coordinates for a finite point, or None."""
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(cell_size) and cell_size > 0.0):
        return None
    return (_clamp_floor_to_i64(x / cell_size), _clamp_floor_to_i64(y / cell_size))


def _remove_from_spatial_grid(
    grid: dict[tuple[int, int], list[int]],
    cell: tuple[int, int],
    slot: int,
) -> None:
    bucket = grid.get(cell)
    if bucket is None:
        return
    try:
        pos = bucket.index(slot)
    except ValueError:
        return
    last = bucket.pop()
    if pos < len(bucket):
        bucket[pos] = last
    if not bucket:
        del grid[cell]


def _enqueue_grid_neighbors(
    grid: dict[tuple[int, int], list[int]],
    center: tuple[int, int],
    active: list[bool],
    is_open: list[bool],
    in_queue: list[bool],
    queue: deque[int],
) -> None:
    cx, cy = center
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            bucket = grid.get((cx + dx, cy + dy))
            if not bucket:
                continue
            for slot in bucket:
                if active[slot] and is_open[slot] and not in_queue[slot]:
                    in_queue[slot] = True
                    queue.append(slot)


def _unit_endpoint_tangent_chunks(chunks: list[np.ndarray], *, at_end: bool) -> tuple[float, float] | None:
    """Return unit forward tangent at start or end of a chunked polyline."""
    if at_end:
        last_chunk = chunks[-1]
        p1x = float(last_chunk[-1, 0])
        p1y = float(last_chunk[-1, 1])
        for chunk in reversed(chunks):
            for idx in range(chunk.shape[0] - 1, -1, -1):
                dx = p1x - float(chunk[idx, 0])
                dy = p1y - float(chunk[idx, 1])
                norm = math.hypot(dx, dy)
                if math.isfinite(norm) and norm > _ENDPOINT_TANGENT_MIN_NORM:
                    return (dx / norm, dy / norm)
        return None
    first_chunk = chunks[0]
    p0x = float(first_chunk[0, 0])
    p0y = float(first_chunk[0, 1])
    for chunk in chunks:
        for idx in range(chunk.shape[0]):
            dx = float(chunk[idx, 0]) - p0x
            dy = float(chunk[idx, 1]) - p0y
            norm = math.hypot(dx, dy)
            if math.isfinite(norm) and norm > _ENDPOINT_TANGENT_MIN_NORM:
                return (dx / norm, dy / norm)
    return None


def _is_closed_endpoints(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    nverts: int,
) -> bool:
    if nverts < 3:
        return False
    return abs(x0 - x1) <= _CLOSED_PATH_ATOL + _CLOSED_PATH_RTOL * abs(x1) and abs(
        y0 - y1
    ) <= _CLOSED_PATH_ATOL + _CLOSED_PATH_RTOL * abs(y1)


def _stitch_level_cyclic_subpaths(
    subpaths: list[tuple[np.ndarray, bool]],
    tol: float = _PROJECTED_SUBPATH_STITCH_TOL_PX,
) -> list[tuple[np.ndarray, bool]]:
    """Reunite open sub-paths split across a cyclic data-array seam (e.g. 0/360 deg).

    Only merges two open sub-paths when their endpoints uniquely match tail-to-head
    within ``tol`` display pixels and their tangents continue smoothly (preventing
    merges at polar pinch points or saddle crossings).
    """
    n = len(subpaths)
    if n < 2:
        return subpaths

    cell_size = tol * (1.0 + _CELL_PADDING_REL) if tol > 0.0 and math.isfinite(tol) else 1.0

    chunks: list[list[np.ndarray]] = [[pts] for pts, _ in subpaths]
    flags: list[bool] = [bool(flag) for _, flag in subpaths]
    nverts: list[int] = [int(pts.shape[0]) for pts, _ in subpaths]
    starts: list[tuple[float, float]] = [(float(pts[0, 0]), float(pts[0, 1])) for pts, _ in subpaths]
    ends: list[tuple[float, float]] = [(float(pts[-1, 0]), float(pts[-1, 1])) for pts, _ in subpaths]

    active: list[bool] = [True] * n
    is_open: list[bool] = [False] * n
    start_cells: list[tuple[int, int] | None] = [None] * n
    end_cells: list[tuple[int, int] | None] = [None] * n
    start_grid: dict[tuple[int, int], list[int]] = {}
    end_grid: dict[tuple[int, int], list[int]] = {}
    queue: deque[int] = deque()
    in_queue: list[bool] = [False] * n

    open_count = 0
    for idx in range(n):
        if nverts[idx] < 2:
            continue
        sx, sy = starts[idx]
        ex, ey = ends[idx]
        if _is_closed_endpoints(sx, sy, ex, ey, nverts[idx]):
            continue
        sc = _spatial_cell_key(sx, sy, cell_size)
        ec = _spatial_cell_key(ex, ey, cell_size)
        if sc is None or ec is None:
            continue
        is_open[idx] = True
        start_cells[idx] = sc
        end_cells[idx] = ec
        start_grid.setdefault(sc, []).append(idx)
        end_grid.setdefault(ec, []).append(idx)
        queue.append(idx)
        in_queue[idx] = True
        open_count += 1

    if open_count < 2:
        return list(subpaths)

    while queue:
        idx_a = queue.popleft()
        in_queue[idx_a] = False
        while active[idx_a] and is_open[idx_a]:
            end_cell_a = end_cells[idx_a]
            if end_cell_a is None:
                break
            cx, cy = end_cell_a
            end_ax, end_ay = ends[idx_a]

            match_b: int | None = None
            start_matches = 0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    bucket = start_grid.get((cx + dx, cy + dy))
                    if not bucket:
                        continue
                    for idx_b in bucket:
                        if idx_b == idx_a:
                            continue
                        sbx, sby = starts[idx_b]
                        if math.hypot(sbx - end_ax, sby - end_ay) <= tol:
                            start_matches += 1
                            match_b = idx_b
                            if start_matches > 1:
                                break
                    if start_matches > 1:
                        break
                if start_matches > 1:
                    break
            if start_matches != 1 or match_b is None:
                break
            idx_b = match_b

            end_matches = 0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    bucket = end_grid.get((cx + dx, cy + dy))
                    if not bucket:
                        continue
                    for idx_other in bucket:
                        eox, eoy = ends[idx_other]
                        if math.hypot(eox - end_ax, eoy - end_ay) <= tol:
                            end_matches += 1
                            if end_matches > 1:
                                break
                    if end_matches > 1:
                        break
                if end_matches > 1:
                    break
            if end_matches != 1:
                break

            t_end = _unit_endpoint_tangent_chunks(chunks[idx_a], at_end=True)
            t_start = _unit_endpoint_tangent_chunks(chunks[idx_b], at_end=False)
            if t_end is None or t_start is None:
                break
            if t_end[0] * t_start[0] + t_end[1] * t_start[1] <= _CYCLIC_STITCH_MIN_TANGENT_DOT:
                break

            old_start_b_cell = start_cells[idx_b]
            old_end_b_cell = end_cells[idx_b]
            if old_start_b_cell is not None:
                _remove_from_spatial_grid(start_grid, old_start_b_cell, idx_b)
            if old_end_b_cell is not None:
                _remove_from_spatial_grid(end_grid, old_end_b_cell, idx_b)
            _remove_from_spatial_grid(end_grid, end_cell_a, idx_a)

            b_chunks = chunks[idx_b]
            if b_chunks[0].shape[0] > 1:
                chunks[idx_a].append(b_chunks[0][1:])
            if len(b_chunks) > 1:
                chunks[idx_a].extend(b_chunks[1:])
            chunks[idx_b] = []
            nverts[idx_a] += nverts[idx_b] - 1
            ends[idx_a] = ends[idx_b]
            flags[idx_a] = flags[idx_a] or flags[idx_b]

            active[idx_b] = False
            is_open[idx_b] = False
            start_cells[idx_b] = None
            end_cells[idx_b] = None

            if old_start_b_cell is not None:
                _enqueue_grid_neighbors(end_grid, old_start_b_cell, active, is_open, in_queue, queue)
            _enqueue_grid_neighbors(end_grid, end_cell_a, active, is_open, in_queue, queue)

            sx_a, sy_a = starts[idx_a]
            ex_a, ey_a = ends[idx_a]
            if _is_closed_endpoints(sx_a, sy_a, ex_a, ey_a, nverts[idx_a]):
                is_open[idx_a] = False
                sc_a = start_cells[idx_a]
                start_cells[idx_a] = None
                end_cells[idx_a] = None
                if sc_a is not None:
                    _remove_from_spatial_grid(start_grid, sc_a, idx_a)
                    _enqueue_grid_neighbors(end_grid, sc_a, active, is_open, in_queue, queue)
                if old_end_b_cell is not None:
                    _enqueue_grid_neighbors(end_grid, old_end_b_cell, active, is_open, in_queue, queue)
                break

            new_end_cell = _spatial_cell_key(ex_a, ey_a, cell_size)
            end_cells[idx_a] = new_end_cell
            if new_end_cell is not None:
                end_grid.setdefault(new_end_cell, []).append(idx_a)
            else:
                is_open[idx_a] = False
                sc_a = start_cells[idx_a]
                start_cells[idx_a] = None
                if sc_a is not None:
                    _remove_from_spatial_grid(start_grid, sc_a, idx_a)
                break

    result: list[tuple[np.ndarray, bool]] = []
    for idx in range(n):
        if not active[idx]:
            continue
        slot_chunks = chunks[idx]
        if len(slot_chunks) == 1:
            merged_pts = slot_chunks[0]
        else:
            merged_pts = np.ascontiguousarray(np.concatenate(slot_chunks, axis=0), dtype=float)
        result.append((merged_pts, flags[idx]))
    return result


def _affine_transform_orientation_sign(transform: Any) -> float:
    """Return +1.0 or -1.0 for non-singular 2D affine transforms, else 0.0."""
    if getattr(transform, "is_affine", False) and hasattr(transform, "get_matrix"):
        mat = np.asarray(transform.get_matrix(), dtype=float)
        if mat.shape == (3, 3):
            det = float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])
            if np.isfinite(det) and det != 0.0:
                return 1.0 if det > 0.0 else -1.0
    return 0.0


def _safe_transform_points(transform: Any, pts: np.ndarray) -> np.ndarray | None:
    """Transform 2D points, returning None on domain or projection errors."""
    try:
        return np.asarray(transform.transform(pts), dtype=float)
    except (ValueError, TypeError, ArithmeticError, RuntimeError):
        return None


def _probe_non_affine_axis_step(
    transform: Any,
    p0: float,
    p1: float,
    disp_0: np.ndarray,
    delta_mag: float,
    axis: int,
) -> tuple[np.ndarray, float] | None:
    """Probe +delta_mag then -delta_mag along one axis for non-projected transforms."""
    for sign in (1.0, -1.0):
        delta = sign * delta_mag
        pt = (
            np.array([[p0 + delta, p1]], dtype=float)
            if axis == 0
            else np.array([[p0, p1 + delta]], dtype=float)
        )
        disp = _safe_transform_points(transform, pt)
        if disp is not None and disp.shape == (1, 2) and np.all(np.isfinite(disp[0])):
            return disp[0] - disp_0, delta
    return None


def _transform_orientation_sign(
    vertices: np.ndarray,
    transform: Any,
    *,
    is_projected: bool = True,
) -> float:
    """Estimate local display handedness (+1 or -1) of ``transform`` on ``vertices``."""
    affine_sign = _affine_transform_orientation_sign(transform)
    if affine_sign != 0.0:
        return affine_sign

    if vertices.ndim != 2 or vertices.shape[0] == 0 or vertices.shape[1] < 2:
        return 0.0

    finite_mask = np.all(np.isfinite(vertices[:, :2]), axis=1)
    if not bool(np.any(finite_mask)):
        return 0.0
    fv = vertices[finite_mask, :2]
    span_x = float(np.max(fv[:, 0]) - np.min(fv[:, 0]))
    span_y = float(np.max(fv[:, 1]) - np.min(fv[:, 1]))

    n_finite = fv.shape[0]
    sample_count = min(5, n_finite)
    sample_indices = np.linspace(0, n_finite - 1, sample_count, dtype=int)

    if is_projected:
        base_x = (
            min(_PROJECTED_PROBE_BASE_MAX, span_x * _PROJECTED_PROBE_BASE_MAX)
            if span_x > 0.0
            else _PROJECTED_PROBE_DEFAULT_STEP
        )
        base_y = (
            min(_PROJECTED_PROBE_BASE_MAX, span_y * _PROJECTED_PROBE_BASE_MAX)
            if span_y > 0.0
            else _PROJECTED_PROBE_DEFAULT_STEP
        )
        for idx in sample_indices:
            p = fv[int(idx)]
            p0 = float(p[0])
            p1 = float(p[1])
            dx = max(base_x, abs(p0) * _PROJECTED_PROBE_REL_STEP, _PROJECTED_PROBE_MIN_STEP)
            eps_y = max(base_y, abs(p1) * _PROJECTED_PROBE_REL_STEP, _PROJECTED_PROBE_MIN_STEP)
            dy = -eps_y if p1 > 80.0 else eps_y
            probe = np.array(
                [
                    [p0, p1],
                    [p0 + dx, p1],
                    [p0, p1 + dy],
                ],
                dtype=float,
            )
            disp = _safe_transform_points(transform, probe)
            if disp is None or disp.shape != (3, 2) or not np.all(np.isfinite(disp)):
                continue
            step_x = disp[1] - disp[0]
            step_y = disp[2] - disp[0]
            # Reject probes that straddled a projection seam
            if (
                float(np.hypot(step_x[0], step_x[1])) > _PROJECTED_PROBE_SEAM_JUMP_PX
                or float(np.hypot(step_y[0], step_y[1])) > _PROJECTED_PROBE_SEAM_JUMP_PX
            ):
                continue
            vx = step_x / dx
            vy = step_y / dy
            det = float(vx[0] * vy[1] - vx[1] * vy[0])
            if np.isfinite(det) and det != 0.0:
                return 1.0 if det > 0.0 else -1.0
        return 0.0

    for idx in sample_indices:
        p = fv[int(idx)]
        p0 = float(p[0])
        p1 = float(p[1])
        dx_mag = max(span_x * 1e-4, abs(p0) * 1e-5, 1e-12)
        dy_mag = max(span_y * 1e-4, abs(p1) * 1e-5, 1e-12)
        probe = np.array(
            [
                [p0, p1],
                [p0 + dx_mag, p1],
                [p0, p1 + dy_mag],
            ],
            dtype=float,
        )
        disp_0: np.ndarray | None = None
        step_x_val: np.ndarray | None = None
        step_y_val: np.ndarray | None = None
        dx = dx_mag
        dy = dy_mag
        disp = _safe_transform_points(transform, probe)
        if disp is not None and disp.shape == (3, 2) and np.all(np.isfinite(disp[0])):
            disp_0 = disp[0]
            if np.all(np.isfinite(disp[1])):
                step_x_val = disp[1] - disp_0
            if np.all(np.isfinite(disp[2])):
                step_y_val = disp[2] - disp_0

        if disp_0 is None:
            base = _safe_transform_points(transform, np.array([[p0, p1]], dtype=float))
            if base is None or base.shape != (1, 2) or not np.all(np.isfinite(base[0])):
                continue
            disp_0 = base[0]

        if step_x_val is None:
            res_x = _probe_non_affine_axis_step(transform, p0, p1, disp_0, dx_mag, 0)
            if res_x is None:
                continue
            step_x_val, dx = res_x

        if step_y_val is None:
            res_y = _probe_non_affine_axis_step(transform, p0, p1, disp_0, dy_mag, 1)
            if res_y is None:
                continue
            step_y_val, dy = res_y

        vx = step_x_val / dx
        vy = step_y_val / dy
        det = float(vx[0] * vy[1] - vx[1] * vy[0])
        if np.isfinite(det) and det != 0.0:
            return 1.0 if det > 0.0 else -1.0
    return 0.0


def _vectorized_projected_orientation_signs(
    vertices_list: list[np.ndarray],
    transform: Any,
) -> list[float]:
    """Compute local projected display handedness (+1, -1, or 0) in one vectorized transform call."""
    count = len(vertices_list)
    if count == 0:
        return []

    affine_sign = _affine_transform_orientation_sign(transform)
    if affine_sign != 0.0:
        return [affine_sign] * count

    probe_chunks: list[np.ndarray] = []
    dx_chunks: list[np.ndarray] = []
    dy_chunks: list[np.ndarray] = []
    sample_ranges: list[tuple[int, int]] = []
    sample_cursor = 0

    for vertices in vertices_list:
        if vertices.ndim != 2 or vertices.shape[0] == 0 or vertices.shape[1] < 2:
            sample_ranges.append((sample_cursor, sample_cursor))
            continue
        pts2 = vertices[:, :2]
        finite_mask = np.all(np.isfinite(pts2), axis=1)
        if not bool(np.any(finite_mask)):
            sample_ranges.append((sample_cursor, sample_cursor))
            continue
        fv = pts2[finite_mask]
        span_x = float(np.max(fv[:, 0]) - np.min(fv[:, 0]))
        span_y = float(np.max(fv[:, 1]) - np.min(fv[:, 1]))

        n_finite = fv.shape[0]
        sample_count = min(5, n_finite)
        sample_indices = np.linspace(0, n_finite - 1, sample_count, dtype=int)
        samples = fv[sample_indices]

        base_x = (
            min(_PROJECTED_PROBE_BASE_MAX, span_x * _PROJECTED_PROBE_BASE_MAX)
            if span_x > 0.0
            else _PROJECTED_PROBE_DEFAULT_STEP
        )
        base_y = (
            min(_PROJECTED_PROBE_BASE_MAX, span_y * _PROJECTED_PROBE_BASE_MAX)
            if span_y > 0.0
            else _PROJECTED_PROBE_DEFAULT_STEP
        )

        p0 = samples[:, 0]
        p1 = samples[:, 1]
        dx = np.maximum(
            np.maximum(base_x, np.abs(p0) * _PROJECTED_PROBE_REL_STEP),
            _PROJECTED_PROBE_MIN_STEP,
        )
        eps_y = np.maximum(
            np.maximum(base_y, np.abs(p1) * _PROJECTED_PROBE_REL_STEP),
            _PROJECTED_PROBE_MIN_STEP,
        )
        dy = np.where(p1 > 80.0, -eps_y, eps_y)

        probes = np.empty((sample_count, 3, 2), dtype=float)
        probes[:, 0, 0] = p0
        probes[:, 0, 1] = p1
        probes[:, 1, 0] = p0 + dx
        probes[:, 1, 1] = p1
        probes[:, 2, 0] = p0
        probes[:, 2, 1] = p1 + dy

        probe_chunks.append(probes.reshape(sample_count * 3, 2))
        dx_chunks.append(dx)
        dy_chunks.append(dy)
        sample_ranges.append((sample_cursor, sample_cursor + sample_count))
        sample_cursor += sample_count

    if sample_cursor == 0:
        return [0.0] * count

    all_probes = np.concatenate(probe_chunks, axis=0)
    disp_all = _safe_transform_points(transform, all_probes)
    if disp_all is None or disp_all.shape != (sample_cursor * 3, 2):
        return [_transform_orientation_sign(v, transform, is_projected=True) for v in vertices_list]

    disp_triples = disp_all.reshape(sample_cursor, 3, 2)
    all_dx = np.concatenate(dx_chunks, axis=0)
    all_dy = np.concatenate(dy_chunks, axis=0)

    with np.errstate(invalid="ignore", over="ignore"):
        valid = np.all(np.isfinite(disp_triples), axis=(1, 2))
        step_x = disp_triples[:, 1, :] - disp_triples[:, 0, :]
        step_y = disp_triples[:, 2, :] - disp_triples[:, 0, :]
        # Reject probes that straddled a projection seam
        valid &= (np.hypot(step_x[:, 0], step_x[:, 1]) <= _PROJECTED_PROBE_SEAM_JUMP_PX) & (
            np.hypot(step_y[:, 0], step_y[:, 1]) <= _PROJECTED_PROBE_SEAM_JUMP_PX
        )
        vx = step_x / all_dx[:, None]
        vy = step_y / all_dy[:, None]
        det = vx[:, 0] * vy[:, 1] - vx[:, 1] * vy[:, 0]
        valid &= np.isfinite(det) & (det != 0.0)

    signs: list[float] = [0.0] * count
    for idx, (start_s, end_s) in enumerate(sample_ranges):
        for s in range(start_s, end_s):
            if bool(valid[s]):
                signs[idx] = 1.0 if float(det[s]) > 0.0 else -1.0
                break
    return signs


def _prepare_projected_level_segments(
    segments: Iterable[Any],
    level: float,
    clockwise: bool,
    transform: Any,
    *,
    positive_clockwise: bool | None = None,
    grid_orientation_sign: float = 0.0,
) -> list[tuple[np.ndarray, bool]]:
    """Prepare raw contour segments for projection, including cyclic-wrap closed loops.

    Detects open geographic-degree segments whose endpoints connect across a ``±360°``
    longitude seam with zero net longitude shift (i.e. a closed loop around a local
    extremum split at ``0/360°`` or ``-180/+180°``, excluding global zonal rings),
    orients the unwrapped loop in display handedness, and marks member segments
    ``raw_closed=True`` before projection.
    """
    raw_verts: list[np.ndarray] = []
    raw_closed_flags: list[bool] = []
    for segment in segments:
        vertices = np.asarray(segment, dtype=float)
        if vertices.ndim != 2 or vertices.shape[0] < 2 or vertices.shape[1] < 2:
            continue
        pts = vertices[:, :2]
        raw_verts.append(pts)
        raw_closed_flags.append(_is_closed_path(pts))

    if not raw_verts:
        return []

    # Step 1: Collect originally closed segments that need display handedness orientation.
    closed_orient_targets: list[tuple[int, float]] = []
    if level != 0.0:
        for idx, (pts, is_closed) in enumerate(zip(raw_verts, raw_closed_flags)):
            if not is_closed:
                continue
            raw_area = _signed_area(pts)
            if raw_area != 0.0:
                closed_orient_targets.append((idx, raw_area))

    # Step 2: Identify open geographic-degree segments forming a closed loop across ±360°.
    open_geo: list[int] = []
    for idx, (pts, is_closed) in enumerate(zip(raw_verts, raw_closed_flags)):
        if is_closed:
            continue
        p0, p1 = pts[0], pts[-1]
        if not (np.all(np.isfinite(p0)) and np.all(np.isfinite(p1))):
            continue
        y_vals = pts[:, 1]
        finite_y = y_vals[np.isfinite(y_vals)]
        if finite_y.size and float(np.min(finite_y)) >= -90.5 and float(np.max(finite_y)) <= 90.5:
            open_geo.append(idx)

    cycle_orient_targets: list[tuple[list[int], float]] = []
    if len(open_geo) >= 2:
        wrap_tol = _PROJECTED_WRAP_TOL_DEG
        lat_cell = wrap_tol * (1.0 + _CELL_PADDING_REL)
        start_lat_buckets: dict[int, list[int]] = {}
        for idx_b in open_geo:
            by = math.floor(float(raw_verts[idx_b][0, 1]) / lat_cell)
            start_lat_buckets.setdefault(by, []).append(idx_b)

        out_edges: dict[int, list[tuple[int, float]]] = {i: [] for i in open_geo}
        in_counts: dict[int, int] = {i: 0 for i in open_geo}
        for idx_a in open_geo:
            end_a = raw_verts[idx_a][-1]
            end_ax = float(end_a[0])
            end_ay = float(end_a[1])
            ay_bucket = math.floor(end_ay / lat_cell)
            for bucket_key in (ay_bucket - 1, ay_bucket, ay_bucket + 1):
                candidates = start_lat_buckets.get(bucket_key)
                if not candidates:
                    continue
                for idx_b in candidates:
                    start_b = raw_verts[idx_b][0]
                    if abs(float(start_b[1]) - end_ay) > wrap_tol:
                        continue
                    dx = float(start_b[0]) - end_ax
                    if abs(abs(dx) - 360.0) <= wrap_tol:
                        shift = -360.0 if dx > 0.0 else 360.0
                        out_edges[idx_a].append((idx_b, shift))
                        in_counts[idx_b] += 1

        next_edge: dict[int, tuple[int, float]] = {}
        for idx_a, edges in out_edges.items():
            if len(edges) == 1:
                idx_b, shift = edges[0]
                if in_counts[idx_b] == 1:
                    next_edge[idx_a] = (idx_b, shift)

        visited: set[int] = set()
        for start_idx in open_geo:
            if start_idx in visited or start_idx not in next_edge:
                continue
            cycle: list[int] = []
            shifts: list[float] = []
            cur = start_idx
            seen_pos: dict[int, int] = {}
            while cur in next_edge and cur not in visited and cur not in seen_pos:
                seen_pos[cur] = len(cycle)
                nxt, sh = next_edge[cur]
                cycle.append(cur)
                shifts.append(sh)
                cur = nxt
            visited.update(cycle)
            if cur not in seen_pos:
                continue
            pos = seen_pos[cur]
            cycle = cycle[pos:]
            shifts = shifts[pos:]
            # Net longitude shift == 0 distinguishes closed local loops from 360° rings.
            if len(cycle) < 2 or abs(sum(shifts)) > _PROJECTED_WRAP_SHIFT_TOL_DEG:
                continue

            for member in cycle:
                raw_closed_flags[member] = True

            if level != 0.0:
                unwrapped_parts = [raw_verts[cycle[0]]]
                cum_shift = 0.0
                for member, sh in zip(cycle[1:], shifts[:-1]):
                    cum_shift += sh
                    shifted = raw_verts[member].copy()
                    shifted[:, 0] += cum_shift
                    unwrapped_parts.append(shifted[1:])
                unwrapped = np.vstack(unwrapped_parts)
                raw_area = _signed_area(unwrapped)
                if raw_area != 0.0:
                    cycle_orient_targets.append((cycle, raw_area))

    # Step 3: Collect remaining open segments needing orientation.
    open_orient_indices: list[int] = []
    if level != 0.0 and grid_orientation_sign != 0.0 and positive_clockwise is not None:
        for idx, is_closed in enumerate(raw_closed_flags):
            if not is_closed:
                open_orient_indices.append(idx)

    # Combine all projected orientation probes into a single vectorized transform call per level.
    if level != 0.0 and (closed_orient_targets or cycle_orient_targets or open_orient_indices):
        probe_vertices: list[np.ndarray] = [raw_verts[idx] for idx, _ in closed_orient_targets]
        n_closed_targets = len(closed_orient_targets)
        probe_vertices.extend(raw_verts[cycle[0]] for cycle, _ in cycle_orient_targets)
        n_cycle_targets = len(cycle_orient_targets)
        probe_vertices.extend(raw_verts[idx] for idx in open_orient_indices)

        det_signs = _vectorized_projected_orientation_signs(probe_vertices, transform)

        for target_pos, (idx, raw_area) in enumerate(closed_orient_targets):
            det_sign = det_signs[target_pos]
            if det_sign != 0.0 and ((raw_area * det_sign) < 0.0) != clockwise:
                raw_verts[idx] = raw_verts[idx][::-1]

        cycle_offset = n_closed_targets
        for target_pos, (cycle, raw_area) in enumerate(cycle_orient_targets):
            det_sign = det_signs[cycle_offset + target_pos]
            if det_sign != 0.0 and ((raw_area * det_sign) < 0.0) != clockwise:
                for member in cycle:
                    raw_verts[member] = raw_verts[member][::-1]

        if positive_clockwise is not None:
            open_offset = n_closed_targets + n_cycle_targets
            for target_pos, idx in enumerate(open_orient_indices):
                det_sign = det_signs[open_offset + target_pos]
                if det_sign != 0.0 and ((grid_orientation_sign * det_sign > 0.0) == positive_clockwise):
                    raw_verts[idx] = raw_verts[idx][::-1]

    return list(zip(raw_verts, raw_closed_flags))


def _build_compound_path(runs: list[np.ndarray]) -> Path:
    """Pack one or more finite 2D vertex runs into a compound Matplotlib ``Path``."""
    if len(runs) == 1:
        return Path(runs[0])
    vertices = np.ascontiguousarray(np.concatenate(runs, axis=0), dtype=np.float64)
    codes = np.full(vertices.shape[0], Path.LINETO, dtype=np.uint8)
    offset = 0
    for run in runs:
        codes[offset] = Path.MOVETO
        offset += run.shape[0]
    path = Path(vertices, codes)
    path.should_simplify = False
    return path


def _extract_projected_polygons(transformed_path: Path) -> list[np.ndarray]:
    """Extract polygons from ``transformed_path`` without cross-run simplification."""
    if getattr(transformed_path, "should_simplify", False):
        verts = np.asarray(transformed_path.vertices, dtype=np.float64)
        codes = transformed_path.codes
        if codes is None:
            return [verts] if verts.shape[0] > 0 else []
        unsimplified = Path(verts, codes)
        unsimplified.should_simplify = False
        raw_polys = unsimplified.to_polygons(closed_only=False)
    else:
        raw_polys = transformed_path.to_polygons(closed_only=False)
    return [np.asarray(poly, dtype=np.float64) for poly in raw_polys]


def _chunk_runs_by_vertex_limit(
    runs: list[np.ndarray],
    max_vertices: int = _PROJECTED_BATCH_MAX_VERTICES,
) -> list[list[np.ndarray]]:
    """Split finite runs into chunks whose total vertex count stays within ``max_vertices``."""
    if not runs:
        return []
    limit = max(2, int(max_vertices))
    chunks: list[list[np.ndarray]] = []
    current: list[np.ndarray] = []
    current_verts = 0
    for run in runs:
        nverts = int(run.shape[0])
        if current and current_verts + nverts > limit:
            chunks.append(current)
            current = [run]
            current_verts = nverts
        else:
            current.append(run)
            current_verts += nverts
    if current:
        chunks.append(current)
    return chunks


def _quick_transform_x_domain(transform: Any) -> tuple[float, float, float | None] | None:
    """Return ``(origin, period, split)`` when ``transform`` wraps a PlateCarree fast path."""
    cur = transform
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        src_crs = getattr(cur, "source_projection", None)
        tgt_crs = getattr(cur, "target_projection", None)
        if src_crs is not None and tgt_crs is not None:
            if type(src_crs).__name__ == "PlateCarree" and type(tgt_crs).__name__ == "PlateCarree":
                src_xlim = getattr(src_crs, "x_limits", None)
                if src_xlim is not None and len(src_xlim) == 2:
                    origin = float(src_xlim[0])
                    period = float(src_xlim[1]) - origin
                    if np.isfinite(period) and period > 0.0:
                        src_params = getattr(src_crs, "proj4_params", {})
                        tgt_params = getattr(tgt_crs, "proj4_params", {})
                        src_pm = float(src_params.get("pm", 0.0))
                        tgt_pm = float(tgt_params.get("pm", 0.0))
                        rem = (tgt_pm - src_pm) % period
                        split = None if rem < 1e-9 or (period - rem) < 1e-9 else origin + rem
                        return (origin, period, split)
            return None
        cur = getattr(cur, "_a", None)
    return None


def _partition_runs_for_projection(
    runs: list[np.ndarray],
    transform: Any,
) -> list[list[np.ndarray]]:
    """Keep runs in compatible fast-path wrap domains when projecting PlateCarree->PlateCarree."""
    if len(runs) <= 1:
        return [runs] if runs else []
    domain = _quick_transform_x_domain(transform)
    if domain is None:
        return [runs]
    origin, period, split = domain
    buckets: dict[tuple[int, int] | None, list[np.ndarray]] = {}
    for run in runs:
        xs = run[:, 0]
        xmin = float(np.min(xs))
        xmax = float(np.max(xs))
        rel_min = xmin - origin
        rel_max = xmax - origin
        b0 = math.floor(rel_min / period)
        if rel_max > (b0 + 1) * period:
            key: tuple[int, int] | None = None
        elif split is None:
            key = (b0, 0)
        else:
            cut = split + b0 * period
            if xmax <= cut:
                key = (b0, 0)
            elif xmin >= cut:
                key = (b0, 1)
            else:
                key = None
        buckets.setdefault(key, []).append(run)
    return list(buckets.values())


def _project_runs_to_polygons(
    runs: list[np.ndarray],
    transform: Any,
    max_vertices: int | None = None,
) -> list[list[np.ndarray]]:
    """Project finite runs via batched compound ``Path`` calls with per-run fallback."""
    limit = _PROJECTED_BATCH_MAX_VERTICES if max_vertices is None else max_vertices
    polygon_groups: list[list[np.ndarray]] = []
    for bucket in _partition_runs_for_projection(runs, transform):
        for chunk in _chunk_runs_by_vertex_limit(bucket, max_vertices=limit):
            if len(chunk) == 1:
                transformed_path = transform.transform_path(Path(chunk[0]))
                polygon_groups.append(_extract_projected_polygons(transformed_path))
                continue
            try:
                transformed_path = transform.transform_path(_build_compound_path(chunk))
                polys = _extract_projected_polygons(transformed_path)
            except Exception:
                for run in chunk:
                    transformed_path = transform.transform_path(Path(run))
                    polygon_groups.append(_extract_projected_polygons(transformed_path))
            else:
                polygon_groups.append(polys)
    return polygon_groups


def _group_prepared_runs_by_closedness(
    prepared_segments: list[tuple[np.ndarray, bool]],
) -> list[tuple[bool, list[np.ndarray]]]:
    """Group finite runs by ``raw_closed`` while preserving first-appearance group order."""
    grouped: dict[bool, list[np.ndarray]] = {}
    for vertices, raw_closed in prepared_segments:
        runs = _split_finite_runs(vertices)
        if runs:
            grouped.setdefault(raw_closed, []).extend(runs)
    return list(grouped.items())


def _project_contour_segment_to_display(vertices: np.ndarray, transform: Any) -> list[np.ndarray]:
    """Project a contour segment via ``transform_path`` into display sub-paths."""
    runs = _split_finite_runs(vertices)
    if not runs:
        return []
    projected: list[np.ndarray] = []
    for polys in _project_runs_to_polygons(runs, transform):
        projected.extend(_stitch_contiguous_display_subpaths(polys))
    return projected


def _iter_level_segments(
    contour_set: Any,
) -> Iterable[tuple[int, float, np.ndarray]]:
    levels = list(getattr(contour_set, "levels", ()))
    allsegs = list(getattr(contour_set, "allsegs", ()))
    for level_index, (level, segments) in enumerate(zip(levels, allsegs)):
        for segment in segments:
            vertices = np.asarray(segment, dtype=float)
            if vertices.ndim == 2 and vertices.shape[0] >= 2 and vertices.shape[1] >= 2:
                yield level_index, float(level), vertices[:, :2]


def _point_at_distance(vertices: np.ndarray, distance: float) -> np.ndarray | None:
    """Find point at given arc-length distance along path (C-accelerated)."""
    return _point_at_distance_c(vertices, distance)


def _select_arrow_end_distances(
    vertices: np.ndarray,
    total_length: float,
    arrow_count: int,
    arrow_length: float,
    min_spacing_override: float | None = None,
) -> np.ndarray:
    """Select optimal arrow placement distances (C-accelerated)."""
    return _select_arrow_end_distances_c(
        vertices, total_length, arrow_count, arrow_length, min_spacing_override
    )


def _segment_total_length(vertices: np.ndarray) -> float:
    deltas = np.diff(vertices, axis=0)
    return float(np.sum(np.hypot(deltas[:, 0], deltas[:, 1])))


def _incoming_arrow_tangent(
    display_vertices: np.ndarray,
    end_distance: float,
    end_point: np.ndarray,
    probe: float,
) -> np.ndarray | None:
    """Return the unit incoming tangent ending at ``end_point`` over ``probe``."""
    if not np.isfinite(probe) or probe <= 0.0:
        return None
    before = _point_at_distance(display_vertices, max(0.0, float(end_distance) - float(probe)))
    if before is None:
        return None
    tx, ty = float(end_point[0] - before[0]), float(end_point[1] - before[1])
    length = float(np.hypot(tx, ty))
    if not np.isfinite(length) or length <= 0.0:
        return None
    return np.array([tx / length, ty / length], dtype=float)


def _build_arrow_triangles_python(
    display_vertices: np.ndarray,
    total_length: float,
    arrow_count: int,
    arrow_length: float,
    arrow_size: float,
    min_spacing_override: float | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Build filled triangle arrowheads instead of V-shaped line segments."""
    triangles = []
    head_metadata = []
    for end_distance in _select_arrow_end_distances(
        display_vertices,
        total_length,
        arrow_count,
        arrow_length,
        min_spacing_override,
    ):
        start = _point_at_distance(
            display_vertices,
            max(0.0, float(end_distance) - arrow_length),
        )
        end = _point_at_distance(display_vertices, float(end_distance))
        if start is None or end is None or np.allclose(start, end):
            continue

        vector = end - start
        vector_length = float(np.hypot(vector[0], vector[1]))
        if not np.isfinite(vector_length) or vector_length <= 0.0:
            continue
        tangent = _incoming_arrow_tangent(
            display_vertices,
            float(end_distance),
            end,
            arrow_length * _INCOMING_TANGENT_PROBE_FRACTION,
        )
        if tangent is None:
            tangent = vector / vector_length
        normal = np.array([-tangent[1], tangent[0]])
        width = vector_length * arrow_size
        base = start

        # Create triangle vertices: tip, left barb, right barb
        triangle = np.array(
            [
                end,
                base + normal * width * 0.5,
                base - normal * width * 0.5,
            ]
        )
        triangles.append(triangle)
        head_metadata.append([start, end])

    return triangles, np.asarray(head_metadata, dtype=float)


def _build_arrow_segments_python(
    display_vertices: np.ndarray,
    total_length: float,
    arrow_count: int,
    arrow_length: float,
    arrow_size: float,
    min_spacing_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    head_segments = []
    head_metadata = []
    for end_distance in _select_arrow_end_distances(
        display_vertices,
        total_length,
        arrow_count,
        arrow_length,
        min_spacing_override,
    ):
        start = _point_at_distance(
            display_vertices,
            max(0.0, float(end_distance) - arrow_length),
        )
        end = _point_at_distance(display_vertices, float(end_distance))
        if start is None or end is None or np.allclose(start, end):
            continue

        vector = end - start
        vector_length = float(np.hypot(vector[0], vector[1]))
        if not np.isfinite(vector_length) or vector_length <= 0.0:
            continue
        tangent = _incoming_arrow_tangent(
            display_vertices,
            float(end_distance),
            end,
            arrow_length * _INCOMING_TANGENT_PROBE_FRACTION,
        )
        if tangent is None:
            tangent = vector / vector_length
        normal = np.array([-tangent[1], tangent[0]])
        width = vector_length * arrow_size
        base = start
        head_segments.extend(
            [
                [end, base + normal * width * 0.5],
                [end, base - normal * width * 0.5],
            ]
        )
        head_metadata.append([start, end])

    return np.asarray(head_segments, dtype=float), np.asarray(head_metadata, dtype=float)


_DEFAULT_BUILD_ARROW_TRIANGLES_PY = _build_arrow_triangles_python
_DEFAULT_BUILD_ARROW_SEGMENTS_PY = _build_arrow_segments_python


def _build_display_arrows(
    display_vertices: np.ndarray,
    total_length: float,
    arrow_count: int,
    local_arrow_length: float,
    arrow_size: float,
    arrow_style: str,
    arrow_angle: float,
    arrow_min_spacing: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build display-space arrowhead geometry and span metadata for one contour path."""
    if arrow_style == "filled":
        if _build_arrow_triangles_python is _DEFAULT_BUILD_ARROW_TRIANGLES_PY:
            display_heads, display_meta = _native_build_filled_arrow_triangles(
                display_vertices,
                total_length,
                arrow_count,
                local_arrow_length,
                arrow_size,
                arrow_min_spacing,
            )
        else:
            display_heads, display_meta = _build_arrow_triangles_python(
                display_vertices,
                total_length,
                arrow_count,
                local_arrow_length,
                arrow_size,
                arrow_min_spacing,
            )
    elif arrow_style == "swept":
        display_heads, display_meta = _native_build_swept_arrow_segments(
            display_vertices,
            total_length,
            arrow_count,
            local_arrow_length,
            arrow_size,
            arrow_angle,
            arrow_min_spacing,
        )
    elif _build_arrow_segments_python is _DEFAULT_BUILD_ARROW_SEGMENTS_PY:
        display_heads, display_meta = _native_build_line_arrow_segments(
            display_vertices,
            total_length,
            arrow_count,
            local_arrow_length,
            arrow_size,
            arrow_min_spacing,
        )
    else:
        display_heads, display_meta = _build_arrow_segments_python(
            display_vertices,
            total_length,
            arrow_count,
            local_arrow_length,
            arrow_size,
            arrow_min_spacing,
        )
    return (
        np.asarray(display_heads, dtype=float),
        np.asarray(display_meta, dtype=float),
    )


def _add_contour_arrows(
    contour_set: Any,
    ax: Any,
    arrow_count: int,
    arrow_size: float,
    arrow_length_fraction: float,
    arrow_length_points: float | None,
    arrow_max_length: float,
    positive_direction: str,
    arrow_color: Any,
    arrow_linewidth: Any,
    zorder: Any,
    arrow_style: str = "swept",
    arrow_angle: float = 22.5,
    arrow_min_spacing: float | None = None,
    arrow_min_path_length: float | None = None,
    grid_orientation_sign: float | None = None,
) -> list[Any]:
    arrows: list[Any] = []
    edgecolors: Any = getattr(contour_set, "get_edgecolors", lambda: [])()
    linewidths: Any = getattr(contour_set, "get_linewidths", lambda: [])()
    linestyles: Any = getattr(contour_set, "get_linestyles", lambda: [])()
    transform = contour_set.get_transform()
    base_zorder = contour_set.get_zorder() if zorder is None else zorder
    dpi = float(ax.figure.dpi)
    dpi_scale = dpi / 72.0
    max_length_pixels = arrow_max_length * dpi_scale
    min_vis_pixels = 4.0 * dpi_scale
    positive_clockwise = positive_direction == "clockwise"
    grid_sign = (
        float(grid_orientation_sign)
        if grid_orientation_sign is not None and np.isfinite(grid_orientation_sign)
        else 0.0
    )

    use_projected_paths = _uses_projected_paths(transform, ax)
    artist_transform = ax.transData if use_projected_paths else transform
    artist_inverted_transform = artist_transform.inverted()

    # Stage 1: Collect all surviving (level, direction, data, display, length) paths.
    path_level_indices: list[int] = []
    path_levels: list[float] = []
    path_directions: list[str] = []
    path_data_verts: list[np.ndarray] = []
    path_display_verts: list[np.ndarray] = []
    path_lengths: list[float] = []

    if use_projected_paths:
        levels = list(getattr(contour_set, "levels", ()))
        allsegs = list(getattr(contour_set, "allsegs", ()))
        if _native_stitch_display_contour_subpaths is not None:
            raw_polys: list[np.ndarray] = []
            poly_seg_ids: list[int] = []
            poly_group_ids: list[int] = []
            poly_raw_closed: list[bool] = []
            poly_orient_modes: list[int] = []
            seg_counter = 0

            for level_index, (raw_level, segments) in enumerate(zip(levels, allsegs)):
                level = float(raw_level)
                clockwise = positive_clockwise if level > 0.0 else not positive_clockwise
                orient_mode = 0 if level == 0.0 else (-1 if clockwise else 1)
                prepared_segments = _prepare_projected_level_segments(
                    segments,
                    level,
                    clockwise,
                    transform,
                    positive_clockwise=positive_clockwise,
                    grid_orientation_sign=grid_sign,
                )
                for raw_closed, runs in _group_prepared_runs_by_closedness(prepared_segments):
                    for polys in _project_runs_to_polygons(runs, transform):
                        for raw_poly in polys:
                            arr = np.asarray(raw_poly, dtype=np.float64)
                            if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2:
                                raw_polys.append(np.ascontiguousarray(arr[:, :2], dtype=np.float64))
                                poly_seg_ids.append(seg_counter)
                                poly_group_ids.append(level_index)
                                poly_raw_closed.append(raw_closed)
                                poly_orient_modes.append(orient_mode)
                        seg_counter += 1

            if raw_polys:
                packed_polys = np.ascontiguousarray(np.concatenate(raw_polys, axis=0), dtype=np.float64)
                poly_offsets = np.empty(len(raw_polys) + 1, dtype=np.intp)
                poly_offsets[0] = 0
                np.cumsum([p.shape[0] for p in raw_polys], out=poly_offsets[1:])
                (
                    out_vertices,
                    out_offsets,
                    out_group_ids,
                    out_raw_closed,
                    out_closed,
                    out_lengths,
                ) = _native_stitch_display_contour_subpaths(
                    packed_polys,
                    poly_offsets,
                    np.asarray(poly_seg_ids, dtype=np.intp),
                    np.asarray(poly_group_ids, dtype=np.intp),
                    np.asarray(poly_raw_closed, dtype=bool),
                    np.asarray(poly_orient_modes, dtype=np.int8),
                    _PROJECTED_SUBPATH_STITCH_TOL_PX,
                    _MIN_PROJECTED_SUBPATH_LENGTH_PX,
                )
                out_vertices = np.ascontiguousarray(out_vertices, dtype=np.float64)
                n_out = len(out_offsets) - 1
                if n_out > 0 and out_vertices.shape[0] > 0:
                    all_data_vertices = np.asarray(
                        artist_inverted_transform.transform(out_vertices),
                        dtype=float,
                    )
                    for idx in range(n_out):
                        v0 = int(out_offsets[idx])
                        v1 = int(out_offsets[idx + 1])
                        if v1 - v0 < 2:
                            continue
                        total_length = float(out_lengths[idx])
                        if not np.isfinite(total_length) or total_length <= _MIN_PROJECTED_SUBPATH_LENGTH_PX:
                            continue
                        data_sub = all_data_vertices[v0:v1]
                        if not bool(np.all(np.isfinite(data_sub))):
                            continue
                        level_index = int(out_group_ids[idx])
                        level = float(levels[level_index])
                        clockwise = positive_clockwise if level > 0.0 else not positive_clockwise
                        if (bool(out_closed[idx]) or bool(out_raw_closed[idx])) and level != 0.0:
                            direction = "clockwise" if clockwise else "counterclockwise"
                        else:
                            direction = "forward"
                        path_level_indices.append(level_index)
                        path_levels.append(level)
                        path_directions.append(direction)
                        path_data_verts.append(data_sub)
                        path_display_verts.append(out_vertices[v0:v1])
                        path_lengths.append(total_length)
        else:
            staged_display: list[np.ndarray] = []
            staged_meta: list[tuple[int, float, str, float]] = []
            for level_index, (raw_level, segments) in enumerate(zip(levels, allsegs)):
                level = float(raw_level)
                clockwise = positive_clockwise if level > 0.0 else not positive_clockwise
                projected_items: list[tuple[np.ndarray, bool]] = []
                prepared_segments = _prepare_projected_level_segments(
                    segments,
                    level,
                    clockwise,
                    transform,
                    positive_clockwise=positive_clockwise,
                    grid_orientation_sign=grid_sign,
                )
                for raw_closed, runs in _group_prepared_runs_by_closedness(prepared_segments):
                    for polys in _project_runs_to_polygons(runs, transform):
                        for subpath in _stitch_contiguous_display_subpaths(polys):
                            projected_items.append((subpath, raw_closed))

                projected_items = _stitch_level_cyclic_subpaths(projected_items)

                for display_vertices, from_raw_closed in projected_items:
                    closed = _is_closed_path(display_vertices)
                    direction = "forward"
                    if closed and level != 0.0:
                        area = _signed_area(display_vertices)
                        if area != 0.0 and (area < 0.0) != clockwise:
                            display_vertices = np.ascontiguousarray(display_vertices[::-1], dtype=float)
                        direction = "clockwise" if clockwise else "counterclockwise"
                    elif from_raw_closed and level != 0.0:
                        direction = "clockwise" if clockwise else "counterclockwise"

                    total_length = _segment_total_length(display_vertices)
                    if not np.isfinite(total_length) or total_length <= _MIN_PROJECTED_SUBPATH_LENGTH_PX:
                        continue
                    staged_display.append(display_vertices)
                    staged_meta.append((level_index, level, direction, total_length))

            if staged_display:
                stacked_display = np.ascontiguousarray(
                    np.concatenate(staged_display, axis=0), dtype=np.float64
                )
                all_data_vertices = np.asarray(
                    artist_inverted_transform.transform(stacked_display), dtype=float
                )
                offset = 0
                for display_vertices, (
                    level_index,
                    level,
                    direction,
                    total_length,
                ) in zip(staged_display, staged_meta):
                    nverts = display_vertices.shape[0]
                    data_sub = all_data_vertices[offset : offset + nverts]
                    offset += nverts
                    if not bool(np.all(np.isfinite(data_sub))):
                        continue
                    path_level_indices.append(level_index)
                    path_levels.append(level)
                    path_directions.append(direction)
                    path_data_verts.append(data_sub)
                    path_display_verts.append(display_vertices)
                    path_lengths.append(total_length)
    else:
        affine_disp_sign = _affine_transform_orientation_sign(transform)
        monotonic_axes_transform = (
            transform == ax.transData
            and ax.get_xscale() in _MONOTONIC_AXES_SCALES
            and ax.get_yscale() in _MONOTONIC_AXES_SCALES
        )
        cached_disp_sign = 0.0

        non_proj_segments = list(_iter_level_segments(contour_set))
        if non_proj_segments:
            seg_verts = [segment for _, _, segment in non_proj_segments]
            seg_offsets = np.empty(len(seg_verts) + 1, dtype=np.intp)
            seg_offsets[0] = 0
            np.cumsum([verts.shape[0] for verts in seg_verts], out=seg_offsets[1:])
            stacked_vertices = np.ascontiguousarray(np.concatenate(seg_verts, axis=0), dtype=float)
            all_display_vertices = np.asarray(transform.transform(stacked_vertices), dtype=float)

            for seg_idx, (level_index, level, vertices) in enumerate(non_proj_segments):
                v0 = int(seg_offsets[seg_idx])
                v1 = int(seg_offsets[seg_idx + 1])
                display_vertices = all_display_vertices[v0:v1]
                if not bool(np.all(np.isfinite(display_vertices))):
                    continue

                closed = _is_closed_path(vertices)
                direction = "forward"
                if closed and level != 0.0:
                    clockwise = positive_clockwise if level > 0.0 else not positive_clockwise
                    area = _signed_area(display_vertices)
                    if area != 0.0 and (area < 0.0) != clockwise:
                        vertices = vertices[::-1]
                        display_vertices = display_vertices[::-1]
                    direction = "clockwise" if clockwise else "counterclockwise"
                elif not closed and level != 0.0 and grid_sign != 0.0:
                    if affine_disp_sign != 0.0:
                        disp_sign = affine_disp_sign
                    elif cached_disp_sign != 0.0:
                        disp_sign = cached_disp_sign
                    else:
                        disp_sign = _transform_orientation_sign(vertices, transform, is_projected=False)
                        if monotonic_axes_transform and disp_sign != 0.0:
                            cached_disp_sign = disp_sign
                    if disp_sign != 0.0 and ((grid_sign * disp_sign > 0.0) == positive_clockwise):
                        vertices = vertices[::-1]
                        display_vertices = display_vertices[::-1]

                total_length = _segment_total_length(display_vertices)
                if not np.isfinite(total_length) or total_length <= 0.0:
                    continue

                path_level_indices.append(level_index)
                path_levels.append(level)
                path_directions.append(direction)
                path_data_verts.append(vertices)
                path_display_verts.append(np.ascontiguousarray(display_vertices, dtype=np.float64))
                path_lengths.append(total_length)

    n_paths = len(path_data_verts)
    if n_paths == 0:
        return arrows

    # Stage 2: Vectorized per-path arrowhead lengths.
    lengths_arr = np.asarray(path_lengths, dtype=np.float64)
    if arrow_length_points is not None:
        local_lengths = np.full(n_paths, float(arrow_length_points) * dpi_scale, dtype=np.float64)
    else:
        local_lengths = np.minimum(lengths_arr * arrow_length_fraction, max_length_pixels)
    local_lengths = np.maximum(local_lengths, np.minimum(min_vis_pixels, lengths_arr * 0.25))
    min_path_lengths_px: np.ndarray | float
    if arrow_min_path_length is None:
        min_path_lengths_px = local_lengths * _DEFAULT_MIN_PATH_ARROW_RATIO
    else:
        min_path_lengths_px = float(arrow_min_path_length) * dpi_scale
    effective_lengths = np.where(lengths_arr >= min_path_lengths_px, local_lengths, 0.0)

    # Stage 3: Build arrowhead geometry (single batched Rust FFI call when available
    # and Python builders are not monkeypatched; otherwise per-path fallback).
    can_use_batched_arrows = (
        _native_build_contour_arrows_batch is not None
        and not (
            arrow_style == "filled" and _build_arrow_triangles_python is not _DEFAULT_BUILD_ARROW_TRIANGLES_PY
        )
        and not (
            arrow_style == "line" and _build_arrow_segments_python is not _DEFAULT_BUILD_ARROW_SEGMENTS_PY
        )
    )

    batches: dict[tuple[int, str], dict[str, Any]] = {}

    def _get_or_create_batch(level_index: int, level: float, direction: str) -> dict[str, Any]:
        key = (level_index, direction)
        batch = batches.get(key)
        if batch is not None:
            return batch
        color = arrow_color
        if color is None and len(edgecolors):
            color = edgecolors[level_index % len(edgecolors)]
        if color is None:
            color = mpl.rcParams["lines.color"]

        linewidth = arrow_linewidth
        if linewidth is None:
            linewidth = linewidths[level_index % len(linewidths)] if len(linewidths) else 1.0
        linestyle = linestyles[level_index % len(linestyles)] if len(linestyles) else "solid"
        linestyle = _line_collection_linestyle_from_contour(linestyle, linewidth)
        batch = {
            "level": level,
            "direction": direction,
            "color": color,
            "linewidth": linewidth,
            "linestyle": linestyle,
            "main_paths": [],
            "data_heads": [],
            "head_metadata": [],
            "path_arrow_counts": [],
            "display_heads": [],
            "display_meta": [],
            "meta_counts": [],
        }
        batches[key] = batch
        return batch

    if can_use_batched_arrows and _native_build_contour_arrows_batch is not None:
        packed_display = np.ascontiguousarray(np.concatenate(path_display_verts, axis=0), dtype=np.float64)
        path_offsets = np.empty(n_paths + 1, dtype=np.intp)
        path_offsets[0] = 0
        np.cumsum([v.shape[0] for v in path_display_verts], out=path_offsets[1:])

        batch_heads, head_offsets, batch_meta, meta_offsets = _native_build_contour_arrows_batch(
            packed_display,
            path_offsets,
            str(arrow_style),
            int(arrow_count),
            effective_lengths,
            float(arrow_size),
            float(arrow_angle),
            None if arrow_min_spacing is None else float(arrow_min_spacing),
        )
        batch_heads = np.asarray(batch_heads, dtype=float)
        batch_meta = np.asarray(batch_meta, dtype=float)

        if batch_heads.size:
            all_data_heads = np.asarray(
                artist_inverted_transform.transform(batch_heads.reshape(-1, 2)),
                dtype=float,
            ).reshape(batch_heads.shape)
            all_valid_heads = np.all(np.isfinite(all_data_heads), axis=(1, 2))
        else:
            all_data_heads = batch_heads
            all_valid_heads = np.empty(0, dtype=bool)

        if batch_meta.size:
            batch_meta = batch_meta.reshape(-1, 2, 2)
            all_data_meta = np.asarray(
                artist_inverted_transform.transform(batch_meta.reshape(-1, 2)),
                dtype=float,
            ).reshape(batch_meta.shape)
            all_valid_meta = np.all(np.isfinite(all_data_meta), axis=(1, 2))
        else:
            all_data_meta = np.empty((0, 2, 2), dtype=float)
            all_valid_meta = np.empty(0, dtype=bool)

        for idx in range(n_paths):
            batch = _get_or_create_batch(path_level_indices[idx], path_levels[idx], path_directions[idx])
            batch["main_paths"].append(path_data_verts[idx])

            h0, h1 = int(head_offsets[idx]), int(head_offsets[idx + 1])
            if h1 > h0 and all_data_heads.size:
                kept_h = all_data_heads[h0:h1][all_valid_heads[h0:h1]]
                if len(kept_h):
                    batch["data_heads"].append(kept_h)

            m0, m1 = int(meta_offsets[idx]), int(meta_offsets[idx + 1])
            if m1 > m0 and all_data_meta.size:
                kept_m = all_data_meta[m0:m1][all_valid_meta[m0:m1]]
                batch["path_arrow_counts"].append(int(kept_m.shape[0]))
                for start, end in kept_m:
                    batch["head_metadata"].append((tuple(start), tuple(end)))
            else:
                batch["path_arrow_counts"].append(0)
    else:
        for idx in range(n_paths):
            batch = _get_or_create_batch(path_level_indices[idx], path_levels[idx], path_directions[idx])
            batch["main_paths"].append(path_data_verts[idx])
            eff_length = float(effective_lengths[idx])
            if eff_length <= 0.0:
                batch["meta_counts"].append(0)
                continue
            display_heads, display_meta = _build_display_arrows(
                path_display_verts[idx],
                path_lengths[idx],
                arrow_count,
                eff_length,
                arrow_size,
                arrow_style,
                arrow_angle,
                arrow_min_spacing,
            )
            if display_heads.size:
                batch["display_heads"].append(display_heads)
            if display_meta.size:
                meta_arr = display_meta.reshape(-1, 2, 2)
                batch["display_meta"].append(meta_arr)
                batch["meta_counts"].append(int(meta_arr.shape[0]))
            else:
                batch["meta_counts"].append(0)

    # Stage 4: Emit one batched collection per (level_index, direction).
    for batch in batches.values():
        level = batch["level"]
        direction = batch["direction"]
        color = batch["color"]
        linewidth = batch["linewidth"]
        linestyle = batch["linestyle"]
        main_paths: list[np.ndarray] = batch["main_paths"]

        if can_use_batched_arrows:
            head_metadata = batch["head_metadata"]
            path_arrow_counts = batch["path_arrow_counts"]
        else:
            head_metadata = []
            path_arrow_counts = []
            if batch["display_meta"]:
                stacked_meta = np.concatenate(batch["display_meta"], axis=0)
                data_meta = np.asarray(
                    artist_inverted_transform.transform(stacked_meta.reshape(-1, 2)),
                    dtype=float,
                ).reshape(stacked_meta.shape)
                valid_meta = np.all(np.isfinite(data_meta), axis=(1, 2))
                offset = 0
                for count in batch["meta_counts"]:
                    sub_valid = valid_meta[offset : offset + count]
                    kept = data_meta[offset : offset + count][sub_valid]
                    path_arrow_counts.append(int(kept.shape[0]))
                    for start, end in kept:
                        head_metadata.append((tuple(start), tuple(end)))
                    offset += count
            else:
                path_arrow_counts = [0] * len(main_paths)

        if arrow_style == "filled":
            line = LineCollection(
                main_paths,
                colors=[color],
                linewidths=[linewidth],
                linestyles=[linestyle],
                transform=artist_transform,
                zorder=base_zorder,
            )
            setattr(line, "_skyborn_contour_level", level)
            setattr(line, "_skyborn_contour_direction", direction)
            setattr(line, "_skyborn_contour_kind", "arrow_contour")
            setattr(line, "_skyborn_contour_arrow_segments", head_metadata)
            setattr(line, "_skyborn_contour_path_count", len(main_paths))
            setattr(line, "_skyborn_contour_path_arrow_counts", path_arrow_counts)
            ax.add_collection(line)
            _copy_line_collection_properties(contour_set, line)
            arrows.append(line)

            if can_use_batched_arrows:
                data_triangles = (
                    np.concatenate(batch["data_heads"], axis=0)
                    if batch["data_heads"]
                    else np.empty((0, 3, 2), dtype=float)
                )
            elif batch["display_heads"]:
                stacked_tris = np.concatenate(batch["display_heads"], axis=0)
                data_triangles = np.asarray(
                    artist_inverted_transform.transform(stacked_tris.reshape(-1, 2)),
                    dtype=float,
                ).reshape(stacked_tris.shape)
                valid_tris = np.all(np.isfinite(data_triangles), axis=(1, 2))
                data_triangles = data_triangles[valid_tris]
            else:
                data_triangles = np.empty((0, 3, 2), dtype=float)

            if len(data_triangles):
                poly = PolyCollection(
                    list(data_triangles),
                    facecolors=[color],
                    edgecolors=[color],
                    linewidths=[linewidth * 0.5],
                    transform=artist_transform,
                    zorder=base_zorder + 0.1,
                )
                setattr(poly, "_skyborn_contour_level", level)
                setattr(poly, "_skyborn_contour_direction", direction)
                setattr(poly, "_skyborn_contour_kind", "arrow_contour_heads")
                ax.add_collection(poly)
                _copy_line_collection_properties(contour_set, poly)
                arrows.append(poly)
        else:
            line_segments: list[np.ndarray] = list(main_paths)
            head_count = 0
            if can_use_batched_arrows:
                if batch["data_heads"]:
                    kept_heads = np.concatenate(batch["data_heads"], axis=0)
                    if len(kept_heads):
                        line_segments.extend(kept_heads)
                        head_count = int(kept_heads.shape[0])
            elif batch["display_heads"]:
                stacked_heads = np.concatenate(batch["display_heads"], axis=0)
                data_heads = np.asarray(
                    artist_inverted_transform.transform(stacked_heads.reshape(-1, 2)),
                    dtype=float,
                ).reshape(stacked_heads.shape)
                valid_heads = np.all(np.isfinite(data_heads), axis=(1, 2))
                kept_heads = data_heads[valid_heads]
                if len(kept_heads):
                    line_segments.extend(kept_heads)
                    head_count = int(kept_heads.shape[0])

            segment_linestyles = [linestyle] * len(main_paths) + ["solid"] * head_count
            line = LineCollection(
                line_segments,
                colors=[color],
                linewidths=[linewidth],
                linestyles=segment_linestyles,
                transform=artist_transform,
                zorder=base_zorder,
            )
            setattr(line, "_skyborn_contour_level", level)
            setattr(line, "_skyborn_contour_direction", direction)
            setattr(line, "_skyborn_contour_kind", "arrow_contour")
            setattr(line, "_skyborn_contour_arrow_segments", head_metadata)
            setattr(line, "_skyborn_contour_path_count", len(main_paths))
            setattr(line, "_skyborn_contour_path_arrow_counts", path_arrow_counts)
            ax.add_collection(line)
            _copy_line_collection_properties(contour_set, line)
            arrows.append(line)

    return arrows


def _label_anchor_away_from_arrows(
    display_path: np.ndarray,
    arrow_midpoints_display: Any,
    closed: bool,
) -> np.ndarray | None:
    if len(display_path) < 2:
        return None
    deltas = np.diff(display_path, axis=0)
    seg_lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    cumulative = np.empty(len(display_path), dtype=float)
    cumulative[0] = 0.0
    np.cumsum(seg_lengths, out=cumulative[1:])
    total_length = float(cumulative[-1])
    if not np.isfinite(total_length) or total_length <= 0.0:
        return None

    # For open paths, keep candidates away from the endpoints: the point
    # farthest from every arrow midpoint is otherwise almost always right at
    # one of the ends (e.g. where the line exits the axes), which pushes
    # labels off to the plot border instead of routing them around arrows.
    if closed:
        lower, upper = 0.0, total_length
    else:
        margin = total_length * 0.35
        lower, upper = margin, max(margin, total_length - margin)

    if len(arrow_midpoints_display) == 0:
        target = (lower + upper) * 0.5
    else:
        mids = np.asarray(arrow_midpoints_display, dtype=float).reshape(-1, 2)
        x = display_path[:, 0]
        y = display_path[:, 1]
        occupied = np.fromiter(
            (cumulative[int(np.argmin((x - mx) ** 2 + (y - my) ** 2))] for mx, my in mids),
            dtype=float,
            count=mids.shape[0],
        )
        candidates = lower + (upper - lower) * _LABEL_CANDIDATE_UNIT
        gaps = np.abs(candidates[:, None] - occupied[None, :])
        if closed:
            gaps = np.minimum(gaps, total_length - gaps)
        target = float(candidates[int(np.argmax(np.min(gaps, axis=1)))])

    clipped = float(np.clip(target, 0.0, total_length))
    idx = int(np.searchsorted(cumulative, clipped, side="left"))
    if idx <= 0:
        return display_path[0].copy()
    if idx >= len(display_path):
        return display_path[-1].copy()
    seg_start = idx - 1
    seg_len = float(seg_lengths[seg_start])
    if seg_len <= 0.0:
        return display_path[seg_start].copy()
    ratio = (clipped - float(cumulative[seg_start])) / seg_len
    return display_path[seg_start] + ratio * deltas[seg_start]


_DEFAULT_LABEL_ANCHOR_PY = _label_anchor_away_from_arrows


def _arrow_contour_label_positions(contour_set: Any) -> list[tuple[float, float]]:
    """Compute ``clabel`` anchor points that avoid ``arrow_contour`` arrowheads.

    For each contour line drawn by ``arrow_contour``, picks the point along
    that line (by arc length in display coordinates) farthest from the
    midpoints of its arrowheads, so a label placed there won't land on top
    of an arrow.
    """
    arrow_artists = getattr(contour_set, "_skyborn_arrow_contour_artists", None) or []
    if not arrow_artists:
        return []

    use_batched_anchors = (
        _native_select_contour_label_anchors_batch is not None
        and _label_anchor_away_from_arrows is _DEFAULT_LABEL_ANCHOR_PY
    )

    positions: list[tuple[float, float]] = []
    inverted_cache: dict[int, tuple[Any, Any]] = {}

    # When the batched Rust kernel is available, collect per-artist display paths
    # and midpoints (with per-artist graceful warning on transform failure), call
    # the Rust kernel once across all paths, then inverse-transform per artist.
    batched_paths: list[np.ndarray] = []
    batched_mids: list[np.ndarray] = []
    batched_mid_counts: list[int] = []
    batched_closed: list[bool] = []
    batched_artist_groups: list[tuple[int, int, Any]] = []

    for line in arrow_artists:
        try:
            get_segments = getattr(line, "get_segments", None)
            segments = get_segments() if callable(get_segments) else []
            if not segments:
                continue

            get_line_transform = getattr(line, "get_transform", None)
            line_transform = (
                get_line_transform() if callable(get_line_transform) else contour_set.get_transform()
            )
            transform_key = id(line_transform)
            cached = inverted_cache.get(transform_key)
            if cached is not None and cached[0] is line_transform:
                inverted_transform = cached[1]
            else:
                inverted_transform = line_transform.inverted()
                inverted_cache[transform_key] = (line_transform, inverted_transform)

            path_count = getattr(line, "_skyborn_contour_path_count", None)
            if path_count is None:
                main_segments = [segments[0]]
            else:
                main_segments = list(segments[: int(path_count)])

            arrow_spans = getattr(line, "_skyborn_contour_arrow_segments", None) or []
            path_arrow_counts = getattr(line, "_skyborn_contour_path_arrow_counts", None)

            # Batch-transform all arrow midpoints for this artist in one call.
            all_midpoints_display = np.empty((0, 2), dtype=float)
            valid_span_mask = np.zeros(len(arrow_spans), dtype=bool)
            if arrow_spans:
                spans_arr = np.asarray(arrow_spans, dtype=float).reshape(-1, 2, 2)
                finite_spans = np.all(np.isfinite(spans_arr), axis=(1, 2))
                if bool(np.any(finite_spans)):
                    midpoints_data = 0.5 * (spans_arr[finite_spans, 0, :] + spans_arr[finite_spans, 1, :])
                    transformed_mids = np.asarray(
                        line_transform.transform(midpoints_data), dtype=float
                    ).reshape(-1, 2)
                    finite_mids = np.all(np.isfinite(transformed_mids), axis=1)
                    all_midpoints_display = np.full((len(arrow_spans), 2), np.nan, dtype=float)
                    finite_indices = np.flatnonzero(finite_spans)
                    kept_indices = finite_indices[finite_mids]
                    all_midpoints_display[kept_indices] = transformed_mids[finite_mids]
                    valid_span_mask[kept_indices] = True

            # Prepare main contour paths and batch-transform their vertices.
            valid_paths: list[tuple[int, np.ndarray]] = []
            vertex_counts: list[int] = []
            for path_idx, raw_seg in enumerate(main_segments):
                path_arr = np.asarray(raw_seg, dtype=float)
                if (
                    path_arr.ndim == 2
                    and path_arr.shape[0] >= 2
                    and path_arr.shape[1] >= 2
                    and bool(np.all(np.isfinite(path_arr[:, :2])))
                ):
                    pts = path_arr[:, :2]
                    valid_paths.append((path_idx, pts))
                    vertex_counts.append(int(pts.shape[0]))
            if not valid_paths:
                continue

            stacked_vertices = np.concatenate([pts for _, pts in valid_paths], axis=0)
            stacked_display = np.asarray(line_transform.transform(stacked_vertices), dtype=float).reshape(
                -1, 2
            )

            if path_arrow_counts is not None and len(path_arrow_counts) == len(main_segments):
                span_offsets = np.cumsum([0, *path_arrow_counts])
            else:
                span_offsets = None

            if use_batched_anchors:
                group_start = len(batched_paths)
                vert_offset = 0
                for (path_idx, _), nverts in zip(valid_paths, vertex_counts):
                    display_path = stacked_display[vert_offset : vert_offset + nverts]
                    vert_offset += nverts
                    if not bool(np.all(np.isfinite(display_path))):
                        continue
                    batched_paths.append(np.ascontiguousarray(display_path, dtype=np.float64))
                    batched_closed.append(_is_closed_path(display_path))
                    if span_offsets is not None:
                        s0 = int(span_offsets[path_idx])
                        s1 = int(span_offsets[path_idx + 1])
                        sub_valid = valid_span_mask[s0:s1]
                        if bool(np.any(sub_valid)):
                            mids = np.ascontiguousarray(
                                all_midpoints_display[s0:s1][sub_valid],
                                dtype=np.float64,
                            )
                            batched_mids.append(mids)
                            batched_mid_counts.append(int(mids.shape[0]))
                        else:
                            batched_mid_counts.append(0)
                    elif bool(np.any(valid_span_mask)):
                        mids = np.ascontiguousarray(all_midpoints_display[valid_span_mask], dtype=np.float64)
                        batched_mids.append(mids)
                        batched_mid_counts.append(int(mids.shape[0]))
                    else:
                        batched_mid_counts.append(0)
                group_end = len(batched_paths)
                if group_end > group_start:
                    batched_artist_groups.append((group_start, group_end, inverted_transform))
            else:
                anchors_display: list[np.ndarray] = []
                vert_offset = 0
                for (path_idx, _), nverts in zip(valid_paths, vertex_counts):
                    display_path = stacked_display[vert_offset : vert_offset + nverts]
                    vert_offset += nverts
                    if not bool(np.all(np.isfinite(display_path))):
                        continue
                    closed = _is_closed_path(display_path)
                    mids_for_path: Any
                    if span_offsets is not None:
                        s0 = int(span_offsets[path_idx])
                        s1 = int(span_offsets[path_idx + 1])
                        sub_valid = valid_span_mask[s0:s1]
                        mids_for_path = (
                            all_midpoints_display[s0:s1][sub_valid] if bool(np.any(sub_valid)) else []
                        )
                    else:
                        mids_for_path = (
                            all_midpoints_display[valid_span_mask] if bool(np.any(valid_span_mask)) else []
                        )

                    anchor_display = _label_anchor_away_from_arrows(display_path, mids_for_path, closed)
                    if anchor_display is not None and bool(np.all(np.isfinite(anchor_display))):
                        anchors_display.append(np.asarray(anchor_display, dtype=float))

                if not anchors_display:
                    continue

                anchors_data = np.asarray(
                    inverted_transform.transform(np.asarray(anchors_display, dtype=float)),
                    dtype=float,
                ).reshape(-1, 2)
                for anchor in anchors_data:
                    if bool(np.all(np.isfinite(anchor))):
                        positions.append((float(anchor[0]), float(anchor[1])))
        except Exception as e:
            # Silently skip problematic contour lines rather than failing
            # the entire label placement. This can happen if the line geometry
            # is degenerate or if coordinate transforms fail.
            import warnings

            warnings.warn(
                f"Failed to compute label position for contour line: {e}",
                RuntimeWarning,
                stacklevel=3,
            )
            continue

    if use_batched_anchors and batched_paths and _native_select_contour_label_anchors_batch is not None:
        packed_paths = np.ascontiguousarray(np.concatenate(batched_paths, axis=0), dtype=np.float64)
        path_offsets = np.empty(len(batched_paths) + 1, dtype=np.intp)
        path_offsets[0] = 0
        np.cumsum([p.shape[0] for p in batched_paths], out=path_offsets[1:])

        packed_mids = (
            np.ascontiguousarray(np.concatenate(batched_mids, axis=0), dtype=np.float64)
            if batched_mids
            else np.empty((0, 2), dtype=np.float64)
        )
        midpoint_offsets = np.empty(len(batched_paths) + 1, dtype=np.intp)
        midpoint_offsets[0] = 0
        np.cumsum(batched_mid_counts, out=midpoint_offsets[1:])

        closed_flags = np.asarray(batched_closed, dtype=bool)
        anchors_all, valid_all = _native_select_contour_label_anchors_batch(
            packed_paths,
            path_offsets,
            packed_mids,
            midpoint_offsets,
            closed_flags,
            int(len(_LABEL_CANDIDATE_UNIT)),
        )
        anchors_all = np.asarray(anchors_all, dtype=float).reshape(-1, 2)
        valid_all = np.asarray(valid_all, dtype=bool).reshape(-1)
        finite_all = valid_all & np.all(np.isfinite(anchors_all), axis=1)

        for group_start, group_end, inverted_transform in batched_artist_groups:
            sub_mask = finite_all[group_start:group_end]
            if not bool(np.any(sub_mask)):
                continue
            try:
                anchors_data = np.asarray(
                    inverted_transform.transform(anchors_all[group_start:group_end][sub_mask]),
                    dtype=float,
                ).reshape(-1, 2)
                for anchor in anchors_data:
                    if bool(np.all(np.isfinite(anchor))):
                        positions.append((float(anchor[0]), float(anchor[1])))
            except Exception as e:
                import warnings

                warnings.warn(
                    f"Failed to compute label position for contour line: {e}",
                    RuntimeWarning,
                    stacklevel=3,
                )
                continue

    return positions


def _install_arrow_remove_hook(contour_set: Any, arrows: list[Any]) -> None:
    original_remove = contour_set.remove

    def _remove(self):
        for arrow in list(arrows):
            try:
                arrow.remove()
            except ValueError:
                pass
        arrows.clear()
        return original_remove()

    contour_set.remove = types.MethodType(_remove, contour_set)
