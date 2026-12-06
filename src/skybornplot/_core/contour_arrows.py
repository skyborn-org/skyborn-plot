"""Arrowed-contour rendering helpers."""

from __future__ import annotations

import types
from typing import Any, Iterable, List, Optional

import matplotlib as mpl
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.path import Path

from ..contour_core import build_arrow_segments as _native_build_arrow_segments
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
from .contour_arrows_core import local_straightness_score as _local_straightness_score_c
from .contour_arrows_core import (
    local_tangent_at_distance as _local_tangent_at_distance_c,
)
from .contour_arrows_core import point_at_distance as _point_at_distance_c
from .contour_arrows_core import (
    select_arrow_end_distances as _select_arrow_end_distances_c,
)


_PROJECTED_SUBPATH_STITCH_TOL_PX = 1e-2
_MIN_PROJECTED_SUBPATH_LENGTH_PX = 0.5
_LABEL_CANDIDATE_UNIT = np.linspace(0.0, 1.0, 200)


def _validate_positive_int(value: Any, name: str) -> int:
    integer = int(value)
    if integer < 1:
        raise ValueError(f"{name} must be at least 1")
    return integer


def _validate_positive_float(value: Any, name: str) -> float:
    scalar = float(value)
    if not np.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _validate_contour_direction(value: Any, name: str) -> str:
    direction = str(value).lower()
    if direction not in {"clockwise", "counterclockwise"}:
        raise ValueError(f"{name} must be 'clockwise' or 'counterclockwise'")
    return direction


def _copy_line_collection_properties(source: Any, target: LineCollection) -> None:
    if hasattr(source, "get_alpha"):
        alpha = source.get_alpha()
        if alpha is not None:
            target.set_alpha(alpha)
    if hasattr(source, "get_antialiaseds"):
        antialiaseds = source.get_antialiaseds()
        if len(antialiaseds):
            target.set_antialiaseds([antialiaseds[0]])
    elif hasattr(source, "get_antialiased"):
        antialiased = source.get_antialiased()
        if len(antialiased):
            target.set_antialiaseds([antialiased[0]])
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
    if not (
        isinstance(linestyle, tuple)
        and len(linestyle) == 2
        and linestyle[1] is not None
    ):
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
    area = 0.5 * (
        np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]) + (x[-1] * y[0] - x[0] * y[-1])
    )
    return float(area) if np.isfinite(area) else 0.0


def _is_closed_path(vertices: np.ndarray) -> bool:
    if len(vertices) < 3:
        return False
    x0, y0 = float(vertices[0, 0]), float(vertices[0, 1])
    x1, y1 = float(vertices[-1, 0]), float(vertices[-1, 1])
    return (
        abs(x0 - x1) <= 1e-8 + 1e-5 * abs(x1)
        and abs(y0 - y1) <= 1e-8 + 1e-5 * abs(y1)
    )


def _orient_closed_vertices(
    vertices: np.ndarray, clockwise: bool, data_to_display_transform: Any
) -> np.ndarray:
    """Orient closed path vertices to the requested direction in display space.

    Parameters
    ----------
    vertices : ndarray
        Path vertices in data coordinates
    clockwise : bool
        Target orientation (True for clockwise in display coordinates)
    data_to_display_transform : matplotlib.transforms.Transform
        Transform from data to display coordinates

    Returns
    -------
    ndarray
        Vertices in data coordinates, potentially reversed to match target orientation
    """
    # Transform to display coordinates for orientation check
    display_vertices = data_to_display_transform.transform(vertices)
    area = _signed_area(display_vertices)
    if not np.isfinite(area) or area == 0.0:
        return vertices
    is_clockwise = area < 0.0
    if is_clockwise == clockwise:
        return vertices
    return vertices[::-1]


def _uses_projected_paths(transform: Any, ax: Any) -> bool:
    """Return True when ``transform`` is a non-linear projected transform."""
    axes_transform = getattr(ax, "transData", None)
    if axes_transform is None or transform == axes_transform:
        return False
    if getattr(transform, "is_affine", False):
        return False
    return hasattr(transform, "transform_path")


def _split_finite_runs(vertices: np.ndarray) -> List[np.ndarray]:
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
) -> List[np.ndarray]:
    """Stitch contiguous sub-paths and filter non-finite or degenerate pieces."""
    chunks: List[np.ndarray] = []
    for raw in polys:
        chunks.extend(_split_finite_runs(raw))
    if not chunks:
        return []

    stitched: List[np.ndarray] = []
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

    valid: List[np.ndarray] = []
    for subpath in stitched:
        length = _segment_total_length(subpath)
        if np.isfinite(length) and length > min_length:
            valid.append(np.ascontiguousarray(subpath, dtype=float))
    return valid


def _unit_endpoint_tangent(
    vertices: np.ndarray, *, at_end: bool
) -> Optional[np.ndarray]:
    """Return unit forward tangent at either the start or end of ``vertices``."""
    nverts = vertices.shape[0]
    if nverts < 2:
        return None
    if at_end:
        p1 = vertices[-1]
        for idx in range(nverts - 2, -1, -1):
            dx = float(p1[0] - vertices[idx, 0])
            dy = float(p1[1] - vertices[idx, 1])
            norm = float(np.hypot(dx, dy))
            if np.isfinite(norm) and norm > 1e-9:
                return np.array([dx / norm, dy / norm], dtype=float)
    else:
        p0 = vertices[0]
        for idx in range(1, nverts):
            dx = float(vertices[idx, 0] - p0[0])
            dy = float(vertices[idx, 1] - p0[1])
            norm = float(np.hypot(dx, dy))
            if np.isfinite(norm) and norm > 1e-9:
                return np.array([dx / norm, dy / norm], dtype=float)
    return None


def _stitch_level_cyclic_subpaths(
    subpaths: List[tuple[np.ndarray, bool]],
    tol: float = _PROJECTED_SUBPATH_STITCH_TOL_PX,
) -> List[tuple[np.ndarray, bool]]:
    """Reunite open sub-paths split across a cyclic data-array seam (e.g. 0/360 deg).

    Only merges two open sub-paths when their endpoints uniquely match tail-to-head
    within ``tol`` display pixels and their tangents continue smoothly (preventing
    merges at polar pinch points or saddle crossings).
    """
    if len(subpaths) < 2:
        return subpaths

    items = list(subpaths)
    merged = True
    while merged and len(items) >= 2:
        merged = False
        open_indices = [
            idx for idx, (pts, _) in enumerate(items) if not _is_closed_path(pts)
        ]
        if len(open_indices) < 2:
            break

        starts = np.array([items[i][0][0] for i in open_indices], dtype=float)
        ends = np.array([items[i][0][-1] for i in open_indices], dtype=float)

        for pos_a, idx_a in enumerate(open_indices):
            end_a = ends[pos_a]
            # Find all other open sub-paths whose start matches end_a within tol
            start_dists = np.hypot(starts[:, 0] - end_a[0], starts[:, 1] - end_a[1])
            start_matches = [
                p for p in np.flatnonzero(start_dists <= tol) if p != pos_a
            ]
            if len(start_matches) != 1:
                continue
            pos_b = int(start_matches[0])
            idx_b = open_indices[pos_b]

            # Ensure no other open sub-path also ends at this junction (unique degree-2)
            end_dists = np.hypot(ends[:, 0] - end_a[0], ends[:, 1] - end_a[1])
            if int(np.sum(end_dists <= tol)) != 1:
                continue

            t_end = _unit_endpoint_tangent(items[idx_a][0], at_end=True)
            t_start = _unit_endpoint_tangent(items[idx_b][0], at_end=False)
            if t_end is None or t_start is None:
                continue
            if float(t_end[0] * t_start[0] + t_end[1] * t_start[1]) <= 0.5:
                continue

            combined_pts = np.ascontiguousarray(
                np.vstack((items[idx_a][0], items[idx_b][0][1:])), dtype=float
            )
            combined_flag = items[idx_a][1] or items[idx_b][1]
            items[idx_a] = (combined_pts, combined_flag)
            items.pop(idx_b)
            merged = True
            break

    return items


def _transform_orientation_sign(vertices: np.ndarray, transform: Any) -> float:
    """Estimate local display handedness (+1 or -1) of ``transform`` on ``vertices``."""
    nverts = vertices.shape[0]
    if nverts == 0:
        return 0.0

    span_x = float(np.nanmax(vertices[:, 0]) - np.nanmin(vertices[:, 0]))
    span_y = float(np.nanmax(vertices[:, 1]) - np.nanmin(vertices[:, 1]))
    span = min(span_x, span_y)
    eps = (
        min(1e-3, max(1e-6, span * 1e-3))
        if np.isfinite(span) and span > 0.0
        else 1e-4
    )

    sample_count = min(5, nverts)
    sample_indices = np.linspace(0, nverts - 1, sample_count, dtype=int)
    for idx in sample_indices:
        p = vertices[int(idx)]
        if not np.all(np.isfinite(p)):
            continue
        dx = eps
        dy = -eps if p[1] > 80.0 else eps
        probe = np.array(
            [
                [p[0], p[1]],
                [p[0] + dx, p[1]],
                [p[0], p[1] + dy],
            ],
            dtype=float,
        )
        try:
            disp = np.asarray(transform.transform(probe), dtype=float)
        except Exception:
            continue
        if not np.all(np.isfinite(disp)):
            continue
        step_x = disp[1] - disp[0]
        step_y = disp[2] - disp[0]
        # Reject probes that straddled a projection seam
        if float(np.hypot(step_x[0], step_x[1])) > 50.0 or float(
            np.hypot(step_y[0], step_y[1])
        ) > 50.0:
            continue
        vx = step_x / dx
        vy = step_y / dy
        det = float(vx[0] * vy[1] - vx[1] * vy[0])
        if np.isfinite(det) and det != 0.0:
            return 1.0 if det > 0.0 else -1.0
    return 0.0


def _project_contour_segment_to_display(
    vertices: np.ndarray, transform: Any
) -> List[np.ndarray]:
    """Project a contour segment via ``transform_path`` into display sub-paths."""
    projected: List[np.ndarray] = []
    for run in _split_finite_runs(vertices):
        transformed_path = transform.transform_path(Path(run))
        polys = transformed_path.to_polygons(closed_only=False)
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


def _point_at_distance(vertices: np.ndarray, distance: float) -> Optional[np.ndarray]:
    """Find point at given arc-length distance along path (C-accelerated)."""
    return _point_at_distance_c(vertices, distance)


def _arrow_end_distances(total_length: float, arrow_count: int) -> np.ndarray:
    spacing = total_length / float(arrow_count)
    return (
        np.linspace(spacing, total_length, arrow_count, endpoint=True) - spacing * 0.5
    )


def _local_straightness_score(
    vertices: np.ndarray,
    distance: float,
    arrow_length: float,
) -> float:
    """Score straightness at given distance for arrow placement (C-accelerated)."""
    return _local_straightness_score_c(vertices, distance, arrow_length)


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


def _build_arrow_triangles_python(
    display_vertices: np.ndarray,
    total_length: float,
    arrow_count: int,
    arrow_length: float,
    arrow_size: float,
    min_spacing_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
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
        tangent = _local_tangent_at_distance_c(
            display_vertices,
            float(end_distance),
            total_length,
            arrow_length * 0.25,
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
        tangent = _local_tangent_at_distance_c(
            display_vertices,
            float(end_distance),
            total_length,
            arrow_length * 0.25,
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

    return np.asarray(head_segments, dtype=float), np.asarray(
        head_metadata, dtype=float
    )


def _build_arrow_segments_swept_python(
    display_vertices: np.ndarray,
    total_length: float,
    arrow_count: int,
    arrow_length: float,
    arrow_size: float,
    arrow_angle: float = 22.5,
    min_spacing_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build NCL-style swept-back arrowhead line segments.

    Mirrors the geometry in NCAR Graphics' ``drwvec.f``: each barb starts at
    the arrow tip and sweeps back at ``arrow_angle`` degrees from the
    reversed shaft direction, rather than fanning out perpendicular to the
    shaft from its base. This produces a narrower, sharper head than the
    flat-backed V used by the default "line" style.
    """
    theta = np.radians(arrow_angle)
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))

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
        tangent = _local_tangent_at_distance_c(
            display_vertices,
            float(end_distance),
            total_length,
            arrow_length * 0.25,
        )
        if tangent is None:
            tangent = vector / vector_length
        normal = np.array([-tangent[1], tangent[0]])
        barb_length = vector_length * arrow_size

        barb_left = end - barb_length * (cos_t * tangent + sin_t * normal)
        barb_right = end - barb_length * (cos_t * tangent - sin_t * normal)
        head_segments.extend(
            [
                [end, barb_left],
                [end, barb_right],
            ]
        )
        head_metadata.append([start, end])

    return np.asarray(head_segments, dtype=float), np.asarray(
        head_metadata, dtype=float
    )


def _build_arrow_segments(
    display_vertices: np.ndarray,
    total_length: float,
    arrow_count: int,
    arrow_length: float,
    arrow_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    del total_length
    return _native_build_arrow_segments(
        display_vertices,
        arrow_count,
        arrow_length,
        arrow_size,
    )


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
) -> List[Any]:
    arrows: List[Any] = []
    edgecolors = getattr(contour_set, "get_edgecolors", lambda: [])()
    linewidths = getattr(contour_set, "get_linewidths", lambda: [])()
    linestyles = getattr(contour_set, "get_linestyles", lambda: [])()
    transform = contour_set.get_transform()
    base_zorder = contour_set.get_zorder() if zorder is None else zorder
    dpi = float(ax.figure.dpi)
    dpi_scale = dpi / 72.0
    max_length_pixels = arrow_max_length * dpi_scale
    min_vis_pixels = 4.0 * dpi_scale
    positive_clockwise = positive_direction == "clockwise"

    use_projected_paths = _uses_projected_paths(transform, ax)
    artist_transform = ax.transData if use_projected_paths else transform
    artist_inverted_transform = artist_transform.inverted()

    # Batch rendered collections by (level_index, direction) so multi-segment
    # contour fields emit O(levels) Matplotlib collections instead of O(segments)
    # while preserving per-level and per-direction artist metadata.
    batches: dict[tuple[int, str], dict[str, Any]] = {}

    def _accumulate_path(
        level_index: int,
        level: float,
        direction: str,
        data_vertices: np.ndarray,
        display_vertices: np.ndarray,
        total_length: float,
    ) -> None:
        if arrow_length_points is not None:
            local_arrow_length = arrow_length_points * dpi_scale
        else:
            local_arrow_length = min(
                total_length * arrow_length_fraction, max_length_pixels
            )
        min_length_pixels = min(min_vis_pixels, total_length * 0.25)
        local_arrow_length = max(local_arrow_length, min_length_pixels)

        display_heads, display_meta = _build_display_arrows(
            display_vertices,
            total_length,
            arrow_count,
            local_arrow_length,
            arrow_size,
            arrow_style,
            arrow_angle,
            arrow_min_spacing,
        )

        key = (level_index, direction)
        batch = batches.get(key)
        if batch is None:
            color = arrow_color
            if color is None and len(edgecolors):
                color = edgecolors[level_index % len(edgecolors)]
            if color is None:
                color = mpl.rcParams["lines.color"]

            linewidth = arrow_linewidth
            if linewidth is None:
                linewidth = (
                    linewidths[level_index % len(linewidths)]
                    if len(linewidths)
                    else 1.0
                )
            linestyle = (
                linestyles[level_index % len(linestyles)]
                if len(linestyles)
                else "solid"
            )
            linestyle = _line_collection_linestyle_from_contour(linestyle, linewidth)
            batch = {
                "level": level,
                "direction": direction,
                "color": color,
                "linewidth": linewidth,
                "linestyle": linestyle,
                "main_paths": [],
                "display_heads": [],
                "display_meta": [],
                "meta_counts": [],
            }
            batches[key] = batch

        batch["main_paths"].append(data_vertices)
        if display_heads.size:
            batch["display_heads"].append(display_heads)
        if display_meta.size:
            meta_arr = display_meta.reshape(-1, 2, 2)
            batch["display_meta"].append(meta_arr)
            batch["meta_counts"].append(int(meta_arr.shape[0]))
        else:
            batch["meta_counts"].append(0)

    if use_projected_paths:
        levels = list(getattr(contour_set, "levels", ()))
        allsegs = list(getattr(contour_set, "allsegs", ()))
        for level_index, (raw_level, segments) in enumerate(zip(levels, allsegs)):
            level = float(raw_level)
            clockwise = positive_clockwise if level > 0.0 else not positive_clockwise
            projected_items: List[tuple[np.ndarray, bool]] = []
            for segment in segments:
                vertices = np.asarray(segment, dtype=float)
                if (
                    vertices.ndim != 2
                    or vertices.shape[0] < 2
                    or vertices.shape[1] < 2
                ):
                    continue
                vertices = vertices[:, :2]
                raw_closed = _is_closed_path(vertices)
                if raw_closed and level != 0.0:
                    raw_area = _signed_area(vertices)
                    det_sign = _transform_orientation_sign(vertices, transform)
                    if raw_area != 0.0 and det_sign != 0.0:
                        if ((raw_area * det_sign) < 0.0) != clockwise:
                            vertices = vertices[::-1]
                for subpath in _project_contour_segment_to_display(vertices, transform):
                    projected_items.append((subpath, raw_closed))

            projected_items = _stitch_level_cyclic_subpaths(projected_items)

            for display_vertices, from_raw_closed in projected_items:
                closed = _is_closed_path(display_vertices)
                direction = "forward"
                if closed and level != 0.0:
                    area = _signed_area(display_vertices)
                    if area != 0.0 and (area < 0.0) != clockwise:
                        display_vertices = np.ascontiguousarray(
                            display_vertices[::-1], dtype=float
                        )
                    direction = "clockwise" if clockwise else "counterclockwise"
                elif from_raw_closed and level != 0.0:
                    direction = "clockwise" if clockwise else "counterclockwise"

                total_length = _segment_total_length(display_vertices)
                if (
                    not np.isfinite(total_length)
                    or total_length <= _MIN_PROJECTED_SUBPATH_LENGTH_PX
                ):
                    continue

                data_vertices = np.asarray(
                    artist_inverted_transform.transform(display_vertices), dtype=float
                )
                if not np.all(np.isfinite(data_vertices)):
                    continue

                _accumulate_path(
                    level_index,
                    level,
                    direction,
                    data_vertices,
                    display_vertices,
                    total_length,
                )
    else:
        for level_index, level, segment in _iter_level_segments(contour_set):
            vertices = segment
            display_vertices = np.asarray(transform.transform(vertices), dtype=float)
            if not np.all(np.isfinite(display_vertices)):
                continue

            closed = _is_closed_path(vertices)
            direction = "forward"
            if closed and level != 0.0:
                clockwise = (
                    positive_clockwise if level > 0.0 else not positive_clockwise
                )
                area = _signed_area(display_vertices)
                if area != 0.0 and (area < 0.0) != clockwise:
                    vertices = vertices[::-1]
                    display_vertices = np.ascontiguousarray(
                        display_vertices[::-1], dtype=float
                    )
                direction = "clockwise" if clockwise else "counterclockwise"

            total_length = _segment_total_length(display_vertices)
            if not np.isfinite(total_length) or total_length <= 0.0:
                continue

            _accumulate_path(
                level_index,
                level,
                direction,
                vertices,
                display_vertices,
                total_length,
            )

    for batch in batches.values():
        level = batch["level"]
        direction = batch["direction"]
        color = batch["color"]
        linewidth = batch["linewidth"]
        linestyle = batch["linestyle"]
        main_paths: List[np.ndarray] = batch["main_paths"]

        head_metadata: List[tuple[tuple[float, float], tuple[float, float]]] = []
        path_arrow_counts: List[int] = []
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
            line._skyborn_contour_level = level
            line._skyborn_contour_direction = direction
            line._skyborn_contour_kind = "arrow_contour"
            line._skyborn_contour_arrow_segments = head_metadata
            line._skyborn_contour_path_count = len(main_paths)
            line._skyborn_contour_path_arrow_counts = path_arrow_counts
            ax.add_collection(line)
            _copy_line_collection_properties(contour_set, line)
            arrows.append(line)

            if batch["display_heads"]:
                stacked_tris = np.concatenate(batch["display_heads"], axis=0)
                data_triangles = np.asarray(
                    artist_inverted_transform.transform(stacked_tris.reshape(-1, 2)),
                    dtype=float,
                ).reshape(stacked_tris.shape)
                valid_tris = np.all(np.isfinite(data_triangles), axis=(1, 2))
                data_triangles = data_triangles[valid_tris]
                if len(data_triangles):
                    poly = PolyCollection(
                        data_triangles,
                        facecolors=[color],
                        edgecolors=[color],
                        linewidths=[linewidth * 0.5],
                        transform=artist_transform,
                        zorder=base_zorder + 0.1,
                    )
                    poly._skyborn_contour_level = level
                    poly._skyborn_contour_direction = direction
                    poly._skyborn_contour_kind = "arrow_contour_heads"
                    ax.add_collection(poly)
                    _copy_line_collection_properties(contour_set, poly)
                    arrows.append(poly)
        else:
            line_segments: List[np.ndarray] = list(main_paths)
            head_count = 0
            if batch["display_heads"]:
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
            line._skyborn_contour_level = level
            line._skyborn_contour_direction = direction
            line._skyborn_contour_kind = "arrow_contour"
            line._skyborn_contour_arrow_segments = head_metadata
            line._skyborn_contour_path_count = len(main_paths)
            line._skyborn_contour_path_arrow_counts = path_arrow_counts
            ax.add_collection(line)
            _copy_line_collection_properties(contour_set, line)
            arrows.append(line)

    return arrows


def _path_cumulative_lengths(vertices: np.ndarray) -> np.ndarray:
    deltas = np.diff(vertices, axis=0)
    lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    cumulative = np.empty(len(vertices), dtype=float)
    cumulative[0] = 0.0
    np.cumsum(lengths, out=cumulative[1:])
    return cumulative


def _nearest_arclength(
    vertices: np.ndarray, cumulative: np.ndarray, point: np.ndarray
) -> float:
    dx = vertices[:, 0] - point[0]
    dy = vertices[:, 1] - point[1]
    index = int(np.argmin(dx * dx + dy * dy))
    return float(cumulative[index])


def _label_anchor_away_from_arrows(
    display_path: np.ndarray,
    arrow_midpoints_display: Any,
    closed: bool,
) -> Optional[np.ndarray]:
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
            (
                cumulative[int(np.argmin((x - mx) ** 2 + (y - my) ** 2))]
                for mx, my in mids
            ),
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


def _arrow_contour_label_positions(contour_set: Any) -> List[tuple[float, float]]:
    """Compute ``clabel`` anchor points that avoid ``arrow_contour`` arrowheads.

    For each contour line drawn by ``arrow_contour``, picks the point along
    that line (by arc length in display coordinates) farthest from the
    midpoints of its arrowheads, so a label placed there won't land on top
    of an arrow.
    """
    arrow_artists = getattr(contour_set, "_skyborn_arrow_contour_artists", None) or []
    if not arrow_artists:
        return []

    positions: List[tuple[float, float]] = []
    inverted_cache: dict[int, Any] = {}

    for line in arrow_artists:
        try:
            get_segments = getattr(line, "get_segments", None)
            segments = get_segments() if callable(get_segments) else []
            if not segments:
                continue

            get_line_transform = getattr(line, "get_transform", None)
            line_transform = (
                get_line_transform()
                if callable(get_line_transform)
                else contour_set.get_transform()
            )
            transform_key = id(line_transform)
            inverted_transform = inverted_cache.get(transform_key)
            if inverted_transform is None:
                inverted_transform = line_transform.inverted()
                inverted_cache[transform_key] = inverted_transform

            path_count = getattr(line, "_skyborn_contour_path_count", None)
            if path_count is None:
                main_segments = [segments[0]]
            else:
                main_segments = list(segments[: int(path_count)])

            arrow_spans = getattr(line, "_skyborn_contour_arrow_segments", None) or []
            path_arrow_counts = getattr(
                line, "_skyborn_contour_path_arrow_counts", None
            )

            # Batch-transform all arrow midpoints for this artist in one call.
            all_midpoints_display = np.empty((0, 2), dtype=float)
            valid_span_mask = np.zeros(len(arrow_spans), dtype=bool)
            if arrow_spans:
                spans_arr = np.asarray(arrow_spans, dtype=float).reshape(-1, 2, 2)
                finite_spans = np.all(np.isfinite(spans_arr), axis=(1, 2))
                if bool(np.any(finite_spans)):
                    midpoints_data = 0.5 * (
                        spans_arr[finite_spans, 0, :] + spans_arr[finite_spans, 1, :]
                    )
                    transformed_mids = np.asarray(
                        line_transform.transform(midpoints_data), dtype=float
                    ).reshape(-1, 2)
                    finite_mids = np.all(np.isfinite(transformed_mids), axis=1)
                    all_midpoints_display = np.full(
                        (len(arrow_spans), 2), np.nan, dtype=float
                    )
                    finite_indices = np.flatnonzero(finite_spans)
                    kept_indices = finite_indices[finite_mids]
                    all_midpoints_display[kept_indices] = transformed_mids[finite_mids]
                    valid_span_mask[kept_indices] = True

            # Prepare main contour paths and batch-transform their vertices.
            valid_paths: List[tuple[int, np.ndarray]] = []
            vertex_counts: List[int] = []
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
            stacked_display = np.asarray(
                line_transform.transform(stacked_vertices), dtype=float
            ).reshape(-1, 2)

            if path_arrow_counts is not None and len(path_arrow_counts) == len(
                main_segments
            ):
                span_offsets = np.cumsum([0, *path_arrow_counts])
            else:
                span_offsets = None

            anchors_display: List[np.ndarray] = []
            vert_offset = 0
            for (path_idx, _), nverts in zip(valid_paths, vertex_counts):
                display_path = stacked_display[vert_offset : vert_offset + nverts]
                vert_offset += nverts
                if not bool(np.all(np.isfinite(display_path))):
                    continue
                closed = _is_closed_path(display_path)
                if span_offsets is not None:
                    s0 = int(span_offsets[path_idx])
                    s1 = int(span_offsets[path_idx + 1])
                    sub_valid = valid_span_mask[s0:s1]
                    mids_for_path = (
                        all_midpoints_display[s0:s1][sub_valid]
                        if bool(np.any(sub_valid))
                        else []
                    )
                else:
                    mids_for_path = (
                        all_midpoints_display[valid_span_mask]
                        if bool(np.any(valid_span_mask))
                        else []
                    )

                anchor_display = _label_anchor_away_from_arrows(
                    display_path, mids_for_path, closed
                )
                if anchor_display is not None and bool(
                    np.all(np.isfinite(anchor_display))
                ):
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

    return positions


def _install_arrow_remove_hook(contour_set: Any, arrows: List[Any]) -> None:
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
