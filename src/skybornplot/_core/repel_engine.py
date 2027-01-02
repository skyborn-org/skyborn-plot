"""Force-directed label repulsion engine and dynamic Matplotlib artist binding."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import matplotlib.collections as mcollections
import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.container import Container
from matplotlib.contour import ContourSet
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.text import Text
from matplotlib.transforms import Bbox, BboxBase, IdentityTransform

from .._artists.dynamic import _DynamicGeometry, _DynamicRefreshHook
from .._plot_rs.repel import solve_repel_labels as _rs_solve_repel_labels
from .._shared.axes import _is_cartopy_crs_like
from .._shared.coords import _filled_float_array, _warn_if_missing_geoaxes_transform
from .geometry import _display_points_to_data
from .result import RepelLabelSet

_PT_TO_IN = 1.0 / 72.0
_DEFAULT_DPI = 100.0
_INV_ROUNDTRIP_TOL_PX = 0.1
_ONLY_MOVE_KEYS = frozenset({"text", "static", "explode", "pull"})
_VALID_MOVE_DIRS = frozenset(
    {
        "",
        "x",
        "y",
        "xy",
        "yx",
        "+x",
        "x+",
        "-x",
        "x-",
        "+y",
        "y+",
        "-y",
        "y-",
        "+x+y",
        "x+y+",
        "+y+x",
        "y+x+",
        "+x-y",
        "x+y-",
        "-y+x",
        "y-x+",
        "-x+y",
        "x-y+",
        "+y-x",
        "y+x-",
        "-x-y",
        "x-y-",
        "-y-x",
        "y-x-",
        "+xy",
        "y+x",
        "-xy",
        "y-x",
        "xy+",
        "+yx",
        "xy-",
        "-yx",
        "yx+",
        "yx-",
    }
)
_LINE_MAX_BOXES = 400
_LINE_MIN_STEP_PX = 8.0
_SCATTER_MAX_BOXES = 500
_SCATTER_MIN_CELL_PX = 4.0


@dataclass(frozen=True)
class _TextAnchorSpec:
    """Immutable original anchor metadata for one managed label Text artist."""

    artist: Text
    anchor_x: float
    anchor_y: float
    anchor_transform: Any
    orig_visible: bool


def _resolve_renderer(axes: Any, renderer: Any) -> Any:
    """Return an active Matplotlib renderer without causing recursive draws."""
    if renderer is not None:
        return renderer
    fig = axes.get_figure()
    if fig is None:
        raise ValueError("Target axes must belong to a Matplotlib figure")
    get_cached = getattr(fig, "_get_renderer", None)
    if callable(get_cached):
        cached = get_cached()
        if cached is not None:
            return cached
    canvas = getattr(fig, "canvas", None)
    if canvas is not None:
        get_renderer = getattr(canvas, "get_renderer", None)
        if callable(get_renderer):
            return get_renderer()
        canvas.draw()
        get_renderer = getattr(canvas, "get_renderer", None)
        if callable(get_renderer):
            return get_renderer()
    raise RuntimeError("Unable to acquire a Matplotlib renderer for label layout")


def _safe_transform_points(transform: Any, points: np.ndarray) -> np.ndarray:
    """Transform `(N, 2)` source points into display space, returning NaN for failures."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    out = np.full(pts.shape, np.nan, dtype=np.float64)
    finite_src = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    if not np.any(finite_src):
        return out

    try:
        transformed = np.asarray(transform.transform(pts[finite_src]), dtype=np.float64)
    except Exception:
        # Per-point fallback ensures one out-of-domain point does not blank valid siblings.
        for idx in np.flatnonzero(finite_src):
            try:
                single = np.asarray(transform.transform(pts[idx : idx + 1]), dtype=np.float64)
                if single.shape == (1, 2) and np.all(np.isfinite(single)):
                    out[idx] = single[0]
            except Exception:
                continue
        return out

    if transformed.shape == (int(np.count_nonzero(finite_src)), 2):
        out[finite_src] = transformed
    return out


def _safe_transform_grouped(
    transforms: list[Any],
    coords: list[tuple[float, float]],
) -> np.ndarray:
    """Batch-transform `(x, y)` coordinates grouped by transform object identity."""
    n = len(transforms)
    out = np.full((n, 2), np.nan, dtype=np.float64)
    if n == 0:
        return out

    groups: dict[int, tuple[Any, list[int], list[tuple[float, float]]]] = {}
    for idx, (transform_obj, xy) in enumerate(zip(transforms, coords)):
        tid = id(transform_obj)
        group = groups.get(tid)
        if group is None:
            groups[tid] = (transform_obj, [idx], [xy])
        else:
            group[1].append(idx)
            group[2].append(xy)

    for transform_obj, group_indices, group_coords in groups.values():
        pts_out = _safe_transform_points(
            transform_obj,
            np.asarray(group_coords, dtype=np.float64),
        )
        out[group_indices] = pts_out
    return out


def _coerce_obstacle_points(avoid_xy: Any) -> np.ndarray:
    """Normalize optional `avoid_xy` obstacle coordinates into an `(M, 2)` float64 array."""
    if avoid_xy is None:
        return np.empty((0, 2), dtype=np.float64)

    if isinstance(avoid_xy, tuple) and len(avoid_xy) == 2:
        is_pair_of_xy_tuples = (
            isinstance(avoid_xy[0], tuple)
            and isinstance(avoid_xy[1], tuple)
            and len(avoid_xy[0]) == 2
            and len(avoid_xy[1]) == 2
        )
        if not is_pair_of_xy_tuples:
            ox = _filled_float_array(avoid_xy[0])
            oy = _filled_float_array(avoid_xy[1])
            if ox.ndim == 1 and oy.ndim == 1 and ox.shape == oy.shape:
                if ox.size == 0:
                    return np.empty((0, 2), dtype=np.float64)
                return np.ascontiguousarray(np.column_stack([ox, oy]), dtype=np.float64)

    arr = _filled_float_array(avoid_xy)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if arr.ndim == 1 and arr.size == 2:
        return np.ascontiguousarray(arr[np.newaxis, :], dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise ValueError("avoid_xy must have shape (M, 2) or be a tuple (x, y) of matching 1D arrays")


def _measure_text_box_and_offset(
    axes: Any,
    text: Text,
    renderer: Any,
    *,
    pos_disp: np.ndarray | None = None,
    fallback_center_disp: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Return `(width_px, height_px, anchor_offset_x_px, anchor_offset_y_px)` for *text*."""
    orig_transform = text.get_transform()
    orig_pos = text.get_position()
    if pos_disp is None:
        try:
            resolved_pos_disp = np.asarray(
                orig_transform.transform(np.asarray([orig_pos], dtype=np.float64)),
                dtype=np.float64,
            )[0]
        except Exception:
            resolved_pos_disp = np.array([np.nan, np.nan], dtype=np.float64)
    else:
        resolved_pos_disp = np.asarray(pos_disp, dtype=np.float64)

    moved_temp = False
    if not np.all(np.isfinite(resolved_pos_disp)):
        text.set_transform(axes.transAxes)
        text.set_position((0.5, 0.5))
        if fallback_center_disp is not None:
            resolved_pos_disp = np.asarray(fallback_center_disp, dtype=np.float64)
        else:
            resolved_pos_disp = np.asarray(
                axes.transAxes.transform(np.asarray([[0.5, 0.5]], dtype=np.float64)),
                dtype=np.float64,
            )[0]
        moved_temp = True

    try:
        bbox = text.get_window_extent(renderer=renderer)
        bbox_patch = text.get_bbox_patch()
        if bbox_patch is not None:
            text.update_bbox_position_size(renderer)
            bbox = Bbox.union([bbox, bbox_patch.get_window_extent(renderer=renderer)])
        width_px = max(float(bbox.width), 0.0)
        height_px = max(float(bbox.height), 0.0)
        center_x = 0.5 * (float(bbox.x0) + float(bbox.x1))
        center_y = 0.5 * (float(bbox.y0) + float(bbox.y1))
        off_x = float(resolved_pos_disp[0]) - center_x
        off_y = float(resolved_pos_disp[1]) - center_y
        if not (np.isfinite(off_x) and np.isfinite(off_y)):
            off_x, off_y = 0.0, 0.0
    finally:
        if moved_temp:
            text.set_transform(orig_transform)
            text.set_position(orig_pos)

    return width_px, height_px, off_x, off_y


def _resolve_nonneg_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return val


def _resolve_positive_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return val


def _resolve_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    val = int(value)
    if isinstance(value, (float, np.floating)) and not float(value).is_integer():
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    if val < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return val


def _resolve_seed(seed: Any) -> int:
    if seed is None:
        return int(np.random.default_rng().integers(0, 2**63))
    if isinstance(seed, (bool, np.bool_)):
        raise ValueError(f"seed must be an integer or None, got {seed!r}")
    if isinstance(seed, (float, np.floating)) and not float(seed).is_integer():
        raise ValueError(f"seed must be an integer or None, got {seed!r}")
    val = int(seed)
    if val < 0:
        raise ValueError(f"seed must be non-negative or None, got {seed!r}")
    return val


def _prepare_leader_collection_kwargs(
    leader_kwargs: dict[str, Any] | None,
    default_zorder: float,
) -> dict[str, Any]:
    """Build Matplotlib LineCollection kwargs for leader lines with clean overrides."""
    kw: dict[str, Any] = dict(leader_kwargs) if leader_kwargs is not None else {}
    if "color" not in kw and "colors" not in kw:
        kw["colors"] = "#666666"
    if "linewidth" not in kw and "linewidths" not in kw and "lw" not in kw:
        kw["linewidths"] = 0.6
    if "alpha" not in kw:
        kw["alpha"] = 0.85
    if "zorder" not in kw:
        kw["zorder"] = default_zorder
    return kw


def _resolve_only_move(only_move: Mapping[str, str] | None) -> dict[str, str]:
    """Validate and normalize ``only_move`` per-force directional constraints."""
    resolved = {"text": "xy", "static": "xy", "explode": "xy", "pull": "xy"}
    if only_move is None:
        return resolved
    if not isinstance(only_move, Mapping):
        raise ValueError(
            f"only_move must be a mapping of force names to directions, got {type(only_move).__name__!r}"
        )
    for key, raw_dir in only_move.items():
        if key not in _ONLY_MOVE_KEYS:
            valid = ", ".join(sorted(_ONLY_MOVE_KEYS))
            raise ValueError(f"Invalid only_move key {key!r}; expected one of: {valid}")
        if not isinstance(raw_dir, str):
            raise ValueError(f"only_move[{key!r}] must be a string, got {type(raw_dir).__name__!r}")
        trimmed = raw_dir.strip()
        if trimmed not in _VALID_MOVE_DIRS:
            raise ValueError(
                f"Invalid only_move direction {raw_dir!r} for {key!r}; "
                "expected '', 'x', 'y', 'xy', '+x', '-x', '+y', '-y', or a valid combination"
            )
        resolved[key] = trimmed
    return resolved


def _resolve_expand_axes(
    expand_axes: bool | float | tuple[float, float] | None,
) -> tuple[float, float] | None:
    """Validate ``expand_axes`` into ``(fx, fy)`` scale factors or ``None``."""
    if expand_axes is None:
        return None
    if isinstance(expand_axes, (bool, np.bool_)):
        return (1.1, 1.1) if bool(expand_axes) else None
    if isinstance(expand_axes, (int, float, np.number)):
        val = _resolve_positive_float(expand_axes, "expand_axes")
        return (val, val)
    if isinstance(expand_axes, (tuple, list, np.ndarray)):
        seq = list(expand_axes)
        if len(seq) != 2:
            raise ValueError(
                f"expand_axes must be a bool, positive float, or 2-tuple (fx, fy), got {expand_axes!r}"
            )
        fx = _resolve_positive_float(seq[0], "expand_axes[0]")
        fy = _resolve_positive_float(seq[1], "expand_axes[1]")
        return (fx, fy)
    raise ValueError(f"expand_axes must be a bool, positive float, or 2-tuple (fx, fy), got {expand_axes!r}")


def _scale_axis_limits(lo: float, hi: float, factor: float, scale: str) -> tuple[float, float]:
    """Scale axis limits ``(lo, hi)`` symmetrically around their midpoint."""
    if not (np.isfinite(lo) and np.isfinite(hi)) or factor == 1.0:
        return (lo, hi)
    if scale == "log" and lo > 0.0 and hi > 0.0:
        log_lo = float(np.log(lo))
        log_hi = float(np.log(hi))
        mid = 0.5 * (log_lo + log_hi)
        half = 0.5 * (log_hi - log_lo) * factor
        return (float(np.exp(mid - half)), float(np.exp(mid + half)))
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * factor
    return (mid - half, mid + half)


def _apply_expand_axes(axes: Any, factors: tuple[float, float] | None) -> None:
    """Expand ``axes`` limits once before initial label layout."""
    if factors is None:
        return
    fx, fy = factors
    if fx != 1.0:
        x0, x1 = axes.get_xlim()
        axes.set_xlim(*_scale_axis_limits(float(x0), float(x1), fx, str(axes.get_xscale())))
    if fy != 1.0:
        y0, y1 = axes.get_ylim()
        axes.set_ylim(*_scale_axis_limits(float(y0), float(y1), fy, str(axes.get_yscale())))


def _resolve_arrowprops(arrowprops: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Validate optional ``arrowprops`` mapping for ``FancyArrowPatch`` connectors."""
    if arrowprops is None:
        return None
    if not isinstance(arrowprops, Mapping):
        raise ValueError(f"arrowprops must be a dict or None, got {type(arrowprops).__name__!r}")
    return dict(arrowprops)


def _prepare_arrow_patch_kwargs(
    arrowprops: dict[str, Any],
    default_zorder: float,
    ensure_inside_axes: bool,
) -> dict[str, Any]:
    """Build ``FancyArrowPatch`` kwargs with sensible defaults and user overrides."""
    kw = dict(arrowprops)
    if "arrowstyle" not in kw:
        kw["arrowstyle"] = "->"
    if "mutation_scale" not in kw:
        kw["mutation_scale"] = 10.0
    if not any(k in kw for k in ("color", "ec", "edgecolor", "fc", "facecolor")):
        kw["color"] = "#666666"
    if "linewidth" not in kw and "lw" not in kw:
        kw["linewidth"] = 0.8
    if "shrinkA" not in kw:
        kw["shrinkA"] = 0.0
    if "shrinkB" not in kw:
        kw["shrinkB"] = 0.0
    if "zorder" not in kw:
        kw["zorder"] = default_zorder
    if "clip_on" not in kw:
        kw["clip_on"] = ensure_inside_axes
    return kw


def _coerce_objects(objects: Any) -> tuple[Any, ...]:
    """Flatten ``objects`` into an immutable tuple of obstacle providers, artists, or ``Bbox`` instances."""
    if objects is None:
        return ()

    items: list[Any] = []

    def _collect(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, BboxBase):
            items.append(item)
            return
        if callable(getattr(item, "_iter_obstacle_artists", None)):
            items.append(item)
            return
        if isinstance(item, Container):
            for child in item.get_children():
                _collect(child)
            return
        if isinstance(item, Artist):
            items.append(item)
            return
        if isinstance(item, (str, bytes)):
            raise TypeError(f"Unsupported obstacle object of type {type(item).__name__!r}")
        if isinstance(item, Iterable):
            for sub in item:
                _collect(sub)
            return
        if hasattr(item, "get_window_extent"):
            items.append(item)
            return
        raise TypeError(f"Unsupported obstacle object of type {type(item).__name__!r}")

    _collect(objects)
    return tuple(items)


def _iter_resolved_obstacle_objects(objects: Iterable[Any]) -> Iterable[Any]:
    """Dynamically expand ``_iter_obstacle_artists()`` providers while avoiding cycles."""
    seen_providers: set[int] = set()

    def _walk(item: Any) -> Iterable[Any]:
        if item is None:
            return
        iter_obstacles = getattr(item, "_iter_obstacle_artists", None)
        if callable(iter_obstacles):
            obj_id = id(item)
            if obj_id in seen_providers:
                return
            seen_providers.add(obj_id)
            try:
                children = iter_obstacles()
            except Exception:
                return
            for child in children:
                yield from _walk(child)
            return
        if isinstance(item, Container):
            for child in item.get_children():
                yield from _walk(child)
            return
        yield item

    for obj in objects:
        yield from _walk(obj)


def _refresh_dynamic_geometry(artist: Any, renderer: Any) -> None:
    """Refresh an attached ``_DynamicGeometry`` without triggering recursive figure draws."""
    geometry = getattr(artist, "geometry", None)
    if isinstance(geometry, _DynamicGeometry):
        geometry.refresh(renderer=renderer)


def _append_valid_box(chunks: list[np.ndarray], x0: float, y0: float, x1: float, y1: float) -> None:
    if np.isfinite(x0) and np.isfinite(y0) and np.isfinite(x1) and np.isfinite(y1):
        bx0, bx1 = (x0, x1) if x0 <= x1 else (x1, x0)
        by0, by1 = (y0, y1) if y0 <= y1 else (y1, y0)
        chunks.append(np.array([[bx0, by0, bx1, by1]], dtype=np.float64))


def _pack_boxes(x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
    """Pack four 1D box-bound arrays into a contiguous ``(K, 4)`` float64 array."""
    out = np.empty((x0.size, 4), dtype=np.float64)
    out[:, 0] = x0
    out[:, 1] = y0
    out[:, 2] = x1
    out[:, 3] = y1
    return out


def _append_valid_poly_bbox(disp: np.ndarray, chunks: list[np.ndarray]) -> bool:
    """Append the finite axis-aligned bounding box of display vertices ``disp``."""
    finite = np.isfinite(disp[:, 0]) & np.isfinite(disp[:, 1])
    if not np.any(finite):
        return False
    valid = disp[finite]
    _append_valid_box(
        chunks,
        float(np.min(valid[:, 0])),
        float(np.min(valid[:, 1])),
        float(np.max(valid[:, 0])),
        float(np.max(valid[:, 1])),
    )
    return True


def _extract_finite_segments(
    disp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(finite, seg_indices, p0, p1, lengths)`` with non-finite segment lengths filtered out."""
    finite = np.isfinite(disp[:, 0]) & np.isfinite(disp[:, 1])
    seg_indices = np.flatnonzero(finite[:-1] & finite[1:])
    if seg_indices.size == 0:
        empty_pts = np.empty((0, 2), dtype=np.float64)
        return finite, seg_indices, empty_pts, empty_pts, np.empty(0, dtype=np.float64)
    p0 = disp[seg_indices]
    p1 = disp[seg_indices + 1]
    deltas = p1 - p0
    lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    finite_len = np.isfinite(lengths)
    if not np.all(finite_len):
        seg_indices = seg_indices[finite_len]
        p0 = p0[finite_len]
        p1 = p1[finite_len]
        lengths = lengths[finite_len]
    return finite, seg_indices, p0, p1, lengths


def _append_disp_polyline_boxes(
    seg_indices: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    lengths: np.ndarray,
    lw_px: float,
    step_px: float,
    chunks: list[np.ndarray],
    *,
    max_boxes: int = _LINE_MAX_BOXES,
    merge_short: bool | None = None,
    cap_strict: bool = False,
) -> int:
    """Append vectorized display-space segment boxes using ``reduceat`` merging and ``repeat`` subdivision."""
    if seg_indices.size == 0 or max_boxes <= 0:
        return 0

    emitted = 0
    is_long = lengths > step_px
    do_merge = seg_indices.size > max_boxes if merge_short is None else merge_short

    short_pos = np.flatnonzero(~is_long)
    if short_pos.size > 0 and emitted < max_boxes:
        s_p0 = p0[short_pos]
        s_p1 = p1[short_pos]
        seg_x0 = np.minimum(s_p0[:, 0], s_p1[:, 0])
        seg_y0 = np.minimum(s_p0[:, 1], s_p1[:, 1])
        seg_x1 = np.maximum(s_p0[:, 0], s_p1[:, 0])
        seg_y1 = np.maximum(s_p0[:, 1], s_p1[:, 1])
        if not do_merge:
            short_boxes = _pack_boxes(seg_x0 - lw_px, seg_y0 - lw_px, seg_x1 + lw_px, seg_y1 + lw_px)
        else:
            s_idx = seg_indices[short_pos]
            s_len = lengths[short_pos]
            cum_len = np.cumsum(s_len)
            arc_bucket = np.floor((cum_len - s_len) / step_px).astype(np.int64)
            group_break = np.empty(short_pos.size, dtype=bool)
            group_break[0] = True
            group_break[1:] = (s_idx[1:] != (s_idx[:-1] + 1)) | (arc_bucket[1:] != arc_bucket[:-1])
            group_starts = np.flatnonzero(group_break)
            short_boxes = _pack_boxes(
                np.minimum.reduceat(seg_x0, group_starts) - lw_px,
                np.minimum.reduceat(seg_y0, group_starts) - lw_px,
                np.maximum.reduceat(seg_x1, group_starts) + lw_px,
                np.maximum.reduceat(seg_y1, group_starts) + lw_px,
            )
        if cap_strict and short_boxes.shape[0] > max_boxes:
            bins = np.linspace(0, short_boxes.shape[0] - 1, max_boxes, dtype=int)
            short_boxes = _pack_boxes(
                np.minimum.reduceat(short_boxes[:, 0], bins),
                np.minimum.reduceat(short_boxes[:, 1], bins),
                np.maximum.reduceat(short_boxes[:, 2], bins),
                np.maximum.reduceat(short_boxes[:, 3], bins),
            )
        chunks.append(short_boxes)
        emitted += int(short_boxes.shape[0])

    long_pos = np.flatnonzero(is_long)
    if long_pos.size > 0 and (not cap_strict or emitted < max_boxes):
        rem = max_boxes - emitted
        if cap_strict and long_pos.size > rem:
            long_pos = long_pos[np.linspace(0, long_pos.size - 1, rem, dtype=int)]
        l_p0 = p0[long_pos]
        l_p1 = p1[long_pos]
        l_len = lengths[long_pos]
        n_subs = np.ceil(l_len / step_px).astype(np.int64)
        total_subs = int(np.sum(n_subs))
        if cap_strict and total_subs > rem:
            extra_budget = max(0, rem - int(long_pos.size))
            extra_want = n_subs - 1
            extra_total = int(np.sum(extra_want))
            if extra_budget == 0 or extra_total == 0:
                n_subs = np.ones(long_pos.size, dtype=np.int64)
            else:
                n_subs = 1 + np.floor(extra_want * (extra_budget / float(extra_total))).astype(np.int64)
            total_subs = int(np.sum(n_subs))
        seg_rep = np.repeat(np.arange(long_pos.size, dtype=np.int64), n_subs)
        n_rep = np.repeat(n_subs, n_subs).astype(np.float64)
        offsets = np.cumsum(n_subs) - n_subs
        sub_idx = np.arange(total_subs, dtype=np.int64) - np.repeat(offsets, n_subs)
        t0 = sub_idx.astype(np.float64) / n_rep
        t1 = (sub_idx + 1).astype(np.float64) / n_rep
        dp = l_p1 - l_p0
        x0 = l_p0[seg_rep, 0] + t0 * dp[seg_rep, 0]
        y0 = l_p0[seg_rep, 1] + t0 * dp[seg_rep, 1]
        x1 = l_p0[seg_rep, 0] + t1 * dp[seg_rep, 0]
        y1 = l_p0[seg_rep, 1] + t1 * dp[seg_rep, 1]
        chunks.append(
            _pack_boxes(
                np.minimum(x0, x1) - lw_px,
                np.minimum(y0, y1) - lw_px,
                np.maximum(x0, x1) + lw_px,
                np.maximum(y0, y1) + lw_px,
            )
        )
        emitted += total_subs

    return emitted


def _extract_line2d_boxes(
    line: Line2D,
    px_per_pt: float,
    chunks: list[np.ndarray],
) -> None:
    xy = np.asarray(line.get_xydata(), dtype=np.float64)
    if xy.ndim != 2 or xy.shape[0] == 0 or xy.shape[1] < 2:
        return
    disp = _safe_transform_points(line.get_transform(), xy[:, :2])
    lw_px = max(0.5 * float(line.get_linewidth()) * px_per_pt, 1.0)
    has_marker = line.get_marker() not in (None, "None", "", " ")
    ms_px = max(0.5 * float(line.get_markersize()) * px_per_pt, lw_px) if has_marker else lw_px

    if disp.shape[0] == 1:
        if np.all(np.isfinite(disp[0])):
            r = ms_px
            _append_valid_box(chunks, disp[0, 0] - r, disp[0, 1] - r, disp[0, 0] + r, disp[0, 1] + r)
        return

    finite, seg_indices, p0, p1, lengths = _extract_finite_segments(disp)
    if seg_indices.size > 0:
        total_len = float(np.sum(lengths))
        step_px = max(_LINE_MIN_STEP_PX, total_len / float(_LINE_MAX_BOXES))
        _append_disp_polyline_boxes(
            seg_indices,
            p0,
            p1,
            lengths,
            lw_px,
            step_px,
            chunks,
            max_boxes=_LINE_MAX_BOXES,
        )

    if has_marker:
        finite_idx = np.flatnonzero(finite)
        if finite_idx.size > 0:
            stride = max(1, int(np.ceil(finite_idx.size / float(_LINE_MAX_BOXES))))
            pts = disp[finite_idx[::stride]]
            chunks.append(
                _pack_boxes(pts[:, 0] - ms_px, pts[:, 1] - ms_px, pts[:, 0] + ms_px, pts[:, 1] + ms_px)
            )


def _bin_points_to_grid(
    px: np.ndarray,
    py: np.ndarray,
    min_x: float,
    min_y: float,
    span_x: float,
    span_y: float,
    cell_px: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Group points into 2D display-pixel cells and return ``(order, group_starts)``."""
    if not np.isfinite(cell_px) or cell_px <= 0.0:
        return None
    if span_x / cell_px > 1e7 or span_y / cell_px > 1e7:
        return None
    ix = np.floor((px - min_x) / cell_px).astype(np.int64)
    iy = np.floor((py - min_y) / cell_px).astype(np.int64)
    stride_x = int(np.max(ix)) + 1
    keys = iy * stride_x + ix
    order = np.argsort(keys)
    sorted_keys = keys[order]
    change = np.empty(sorted_keys.size, dtype=bool)
    change[0] = True
    change[1:] = sorted_keys[1:] != sorted_keys[:-1]
    return order, np.flatnonzero(change)


def _merge_scatter_boxes_to_grid(
    px: np.ndarray,
    py: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    r_px: np.ndarray,
    max_boxes: int,
) -> np.ndarray:
    """Merge dense scatter marker boxes into conservative enclosing display-pixel grid cells."""
    min_x = float(np.min(px))
    max_x = float(np.max(px))
    min_y = float(np.min(py))
    max_y = float(np.max(py))
    span_x = max_x - min_x
    span_y = max_y - min_y

    if span_x == 0.0 and span_y == 0.0:
        return np.array(
            [[float(np.min(x0)), float(np.min(y0)), float(np.max(x1)), float(np.max(y1))]],
            dtype=np.float64,
        )

    if span_x > 0.0 and span_y > 0.0:
        s_sum = span_x + span_y
        s_prod = span_x * span_y
        disc = s_sum * s_sum + 4.0 * s_prod * float(max_boxes - 1)
        u = (-s_sum + float(np.sqrt(disc))) / (2.0 * s_prod)
        c_guaranteed = (1.0 / u) * 1.001
    else:
        c_guaranteed = ((span_x + span_y) / float(max_boxes - 1)) * 1.001

    c_fine = max(_SCATTER_MIN_CELL_PX, 2.0 * float(np.median(r_px)), c_guaranteed * 0.25)
    binned: tuple[np.ndarray, np.ndarray] | None = None
    if c_fine < c_guaranteed:
        cand = _bin_points_to_grid(px, py, min_x, min_y, span_x, span_y, c_fine)
        if cand is not None and cand[1].size <= max_boxes:
            binned = cand

    if binned is None:
        binned = _bin_points_to_grid(px, py, min_x, min_y, span_x, span_y, c_guaranteed)

    if binned is None:
        return np.array(
            [[float(np.min(x0)), float(np.min(y0)), float(np.max(x1)), float(np.max(y1))]],
            dtype=np.float64,
        )

    order, starts = binned
    merged = np.empty((starts.size, 4), dtype=np.float64)
    merged[:, 0] = np.minimum.reduceat(x0[order], starts)
    merged[:, 1] = np.minimum.reduceat(y0[order], starts)
    merged[:, 2] = np.maximum.reduceat(x1[order], starts)
    merged[:, 3] = np.maximum.reduceat(y1[order], starts)
    return merged


def _split_path_polylines(path: Any) -> list[np.ndarray]:
    """Split a Matplotlib ``Path`` into vertex arrays for each disconnected subpath."""
    try:
        polys = path.to_polygons(closed_only=False)
    except Exception:
        polys = []
    out: list[np.ndarray] = []
    for poly in polys:
        arr = np.asarray(poly, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 2:
            out.append(arr[:, :2])
    if out:
        return out
    verts = np.asarray(getattr(path, "vertices", ()), dtype=np.float64)
    if verts.ndim == 2 and verts.shape[0] > 0 and verts.shape[1] >= 2:
        return [verts[:, :2]]
    return []


def _has_explicit_collection_offsets(collection: Any) -> tuple[bool, np.ndarray]:
    """Distinguish explicit scatter/offset collections from default zero-offset geometry collections."""
    raw_offsets = collection.get_offsets()
    offsets = np.asarray(np.ma.filled(raw_offsets, np.nan), dtype=np.float64)
    if offsets.ndim != 2 or offsets.shape[0] == 0 or offsets.shape[1] < 2:
        return False, np.empty((0, 2), dtype=np.float64)
    if offsets.shape[0] == 1 and np.all(offsets[0, :2] == 0.0):
        sizes = (
            np.asarray(collection.get_sizes(), dtype=np.float64).ravel()
            if hasattr(collection, "get_sizes")
            else np.empty(0, dtype=np.float64)
        )
        if sizes.size == 0 and isinstance(collection.get_offset_transform(), IdentityTransform):
            return False, offsets
    return True, offsets


def _extract_polylines_boxes(
    polylines: list[np.ndarray],
    transform: Any,
    linewidths_pt: np.ndarray,
    px_per_pt: float,
    chunks: list[np.ndarray],
    *,
    max_boxes: int = _LINE_MAX_BOXES,
) -> None:
    """Extract display-space segment boxes from one or more polylines with a strict box cap."""
    n_lws = int(linewidths_pt.size)
    valid_items: list[tuple[np.ndarray, float]] = []
    for idx, poly in enumerate(polylines):
        arr = np.asarray(poly, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
            continue
        lw_pt = float(linewidths_pt[idx % n_lws]) if n_lws > 0 else 1.5
        lw_px = max(0.5 * lw_pt * px_per_pt, 1.0) if np.isfinite(lw_pt) else 1.0
        valid_items.append((arr[:, :2], lw_px))

    if not valid_items or max_boxes <= 0:
        return

    if len(valid_items) > max_boxes:
        sample_idx = np.linspace(0, len(valid_items) - 1, max_boxes, dtype=int)
        valid_items = [valid_items[int(i)] for i in sample_idx]

    prepared: list[tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    total_len = 0.0
    total_segs = 0
    for pts, lw_px in valid_items:
        disp = _safe_transform_points(transform, pts)
        _, seg_indices, p0, p1, lengths = _extract_finite_segments(disp)
        prepared.append((disp, lw_px, seg_indices, p0, p1, lengths))
        if lengths.size > 0:
            total_len += float(np.sum(lengths))
            total_segs += int(seg_indices.size)

    step_px = max(_LINE_MIN_STEP_PX, total_len / float(max_boxes))
    merge_short = total_segs > max_boxes
    emitted = 0

    for disp, lw_px, seg_indices, p0, p1, lengths in prepared:
        rem = max_boxes - emitted
        if rem <= 0:
            break
        if disp.shape[0] == 1:
            if np.all(np.isfinite(disp[0])):
                px, py = float(disp[0, 0]), float(disp[0, 1])
                _append_valid_box(chunks, px - lw_px, py - lw_px, px + lw_px, py + lw_px)
                emitted += 1
            continue
        emitted += _append_disp_polyline_boxes(
            seg_indices,
            p0,
            p1,
            lengths,
            lw_px,
            step_px,
            chunks,
            max_boxes=rem,
            merge_short=merge_short,
            cap_strict=True,
        )


def _extract_paths_boxes(
    paths: Iterable[Any],
    transform: Any,
    chunks: list[np.ndarray],
    *,
    max_boxes: int = _LINE_MAX_BOXES,
    offsets: np.ndarray | None = None,
    offset_transform: Any = None,
) -> None:
    """Extract bounded per-polygon display-space boxes from Matplotlib ``Path`` instances."""
    if max_boxes <= 0:
        return

    path_list = list(paths)
    if not path_list:
        return

    if offsets is not None and offsets.shape[0] > 0 and offset_transform is not None:
        offsets_disp = _safe_transform_points(offset_transform, offsets[:, :2])
        n_paths = len(path_list)
        n_offsets = int(offsets_disp.shape[0])
        n_items = max(n_paths, n_offsets)
        indices = (
            np.linspace(0, n_items - 1, max_boxes, dtype=int)
            if n_items > max_boxes
            else np.arange(n_items, dtype=int)
        )
        emitted = 0
        for idx in indices:
            if emitted >= max_boxes:
                break
            off = offsets_disp[int(idx) % n_offsets]
            if not (np.isfinite(off[0]) and np.isfinite(off[1])):
                continue
            for verts in _split_path_polylines(path_list[int(idx) % n_paths]):
                if emitted >= max_boxes:
                    break
                disp = _safe_transform_points(transform, verts) + off
                if _append_valid_poly_bbox(disp, chunks):
                    emitted += 1
        return

    polys: list[np.ndarray] = []
    for path in path_list:
        polys.extend(_split_path_polylines(path))
    if not polys:
        return
    if len(polys) > max_boxes:
        sample_idx = np.linspace(0, len(polys) - 1, max_boxes, dtype=int)
        polys = [polys[int(i)] for i in sample_idx]

    for verts in polys:
        _append_valid_poly_bbox(_safe_transform_points(transform, verts), chunks)


def _extract_line_collection_boxes(
    collection: LineCollection,
    renderer: Any,
    px_per_pt: float,
    chunks: list[np.ndarray],
) -> None:
    _refresh_dynamic_geometry(collection, renderer)
    segments = list(collection.get_segments())
    if not segments:
        return
    lws = np.asarray(collection.get_linewidth(), dtype=np.float64).ravel()
    _extract_polylines_boxes(segments, collection.get_transform(), lws, px_per_pt, chunks)


def _extract_poly_collection_boxes(
    collection: PolyCollection,
    renderer: Any,
    chunks: list[np.ndarray],
) -> None:
    _refresh_dynamic_geometry(collection, renderer)
    paths = collection.get_paths()
    if not paths:
        return
    has_offsets, offsets = _has_explicit_collection_offsets(collection)
    _extract_paths_boxes(
        paths,
        collection.get_transform(),
        chunks,
        offsets=offsets if has_offsets else None,
        offset_transform=collection.get_offset_transform() if has_offsets else None,
    )


def _extract_path_collection_boxes(
    collection: PathCollection,
    renderer: Any,
    px_per_pt: float,
    chunks: list[np.ndarray],
    *,
    viewport_bbox: tuple[float, float, float, float] | None = None,
) -> None:
    _refresh_dynamic_geometry(collection, renderer)
    has_offsets, offsets = _has_explicit_collection_offsets(collection)
    if has_offsets:
        disp = _safe_transform_points(collection.get_offset_transform(), offsets[:, :2])
        finite = np.isfinite(disp[:, 0]) & np.isfinite(disp[:, 1])
        if not np.any(finite):
            return
        valid_idx = np.flatnonzero(finite)
        pts = disp[valid_idx]
        n_valid = pts.shape[0]

        sizes = np.asarray(collection.get_sizes(), dtype=np.float64).ravel()
        if sizes.size == 0:
            r_px = np.full(n_valid, max(0.5 * 6.0 * px_per_pt, 1.0), dtype=np.float64)
        elif sizes.size == 1:
            s_val = float(sizes[0])
            if not np.isfinite(s_val):
                return
            r_val = max(0.5 * float(np.sqrt(max(s_val, 0.0))) * px_per_pt, 1.0)
            r_px = np.full(n_valid, r_val, dtype=np.float64)
        else:
            s_vals = sizes[valid_idx % sizes.size]
            finite_s = np.isfinite(s_vals)
            if not np.all(finite_s):
                if not np.any(finite_s):
                    return
                pts = pts[finite_s]
                s_vals = s_vals[finite_s]
            r_px = np.maximum(0.5 * np.sqrt(np.maximum(s_vals, 0.0)) * px_per_pt, 1.0)

        px = pts[:, 0]
        py = pts[:, 1]
        x0 = px - r_px
        y0 = py - r_px
        x1 = px + r_px
        y1 = py + r_px

        if px.size <= _SCATTER_MAX_BOXES:
            chunks.append(_pack_boxes(x0, y0, x1, y1))
            return

        if viewport_bbox is not None:
            vx0, vy0, vx1, vy1 = viewport_bbox
            in_view = (x1 >= vx0) & (x0 <= vx1) & (y1 >= vy0) & (y0 <= vy1)
            if not np.any(in_view):
                return
            px = px[in_view]
            py = py[in_view]
            x0 = x0[in_view]
            y0 = y0[in_view]
            x1 = x1[in_view]
            y1 = y1[in_view]
            r_px = r_px[in_view]
            if px.size <= _SCATTER_MAX_BOXES:
                chunks.append(_pack_boxes(x0, y0, x1, y1))
                return

        chunks.append(_merge_scatter_boxes_to_grid(px, py, x0, y0, x1, y1, r_px, _SCATTER_MAX_BOXES))
        return

    paths = collection.get_paths()
    if paths:
        _extract_paths_boxes(paths, collection.get_transform(), chunks)
        return
    bbox = collection.get_window_extent(renderer=renderer)
    _append_valid_box(chunks, float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1))


def _extract_contour_set_boxes(
    contour_set: ContourSet,
    renderer: Any,
    px_per_pt: float,
    chunks: list[np.ndarray],
    *,
    viewport_bbox: tuple[float, float, float, float] | None = None,
) -> None:
    if hasattr(contour_set, "get_paths"):
        paths = list(contour_set.get_paths())
        if not paths:
            return
        transform = contour_set.get_transform()
        if getattr(contour_set, "filled", False):
            _extract_paths_boxes(paths, transform, chunks)
            return
        raw_lws = (
            np.asarray(contour_set.get_linewidths(), dtype=np.float64).ravel()
            if hasattr(contour_set, "get_linewidths")
            else np.empty(0, dtype=np.float64)
        )
        n_lws = int(raw_lws.size)
        polylines: list[np.ndarray] = []
        poly_lws: list[float] = []
        for idx, path in enumerate(paths):
            lw_val = float(raw_lws[idx % n_lws]) if n_lws > 0 else 1.5
            for sub in _split_path_polylines(path):
                polylines.append(sub)
                poly_lws.append(lw_val)
        if polylines:
            _extract_polylines_boxes(
                polylines,
                transform,
                np.asarray(poly_lws, dtype=np.float64),
                px_per_pt,
                chunks,
            )
        return

    for coll in getattr(contour_set, "collections", ()):
        if isinstance(coll, Artist) and not coll.get_visible():
            continue
        if isinstance(coll, LineCollection):
            _extract_line_collection_boxes(coll, renderer, px_per_pt, chunks)
        elif isinstance(coll, PolyCollection):
            _extract_poly_collection_boxes(coll, renderer, chunks)
        elif isinstance(coll, PathCollection):
            _extract_path_collection_boxes(
                coll,
                renderer,
                px_per_pt,
                chunks,
                viewport_bbox=viewport_bbox,
            )
        elif hasattr(coll, "get_window_extent"):
            bbox = coll.get_window_extent(renderer=renderer)
            _append_valid_box(chunks, float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1))


def _extract_object_obstacle_boxes(
    objects: tuple[Any, ...],
    renderer: Any,
    px_per_pt: float,
    *,
    viewport_bbox: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Convert Matplotlib artists, Skyborn plot sets, and ``Bbox`` entries to display-space ``(K, 4)`` boxes."""
    if not objects:
        return np.empty((0, 4), dtype=np.float64)

    chunks: list[np.ndarray] = []
    for obj in _iter_resolved_obstacle_objects(objects):
        if isinstance(obj, BboxBase):
            _append_valid_box(chunks, float(obj.x0), float(obj.y0), float(obj.x1), float(obj.y1))
            continue
        if isinstance(obj, Artist):
            if getattr(obj, "axes", None) is None and getattr(obj, "figure", None) is None:
                continue
            if not obj.get_visible():
                continue
        try:
            if isinstance(obj, Line2D):
                _extract_line2d_boxes(obj, px_per_pt, chunks)
            elif isinstance(obj, LineCollection):
                _extract_line_collection_boxes(obj, renderer, px_per_pt, chunks)
            elif isinstance(obj, PolyCollection):
                _extract_poly_collection_boxes(obj, renderer, chunks)
            elif isinstance(obj, PathCollection):
                _extract_path_collection_boxes(
                    obj,
                    renderer,
                    px_per_pt,
                    chunks,
                    viewport_bbox=viewport_bbox,
                )
            elif isinstance(obj, ContourSet):
                _extract_contour_set_boxes(
                    obj,
                    renderer,
                    px_per_pt,
                    chunks,
                    viewport_bbox=viewport_bbox,
                )
            elif isinstance(obj, Text):
                bbox = obj.get_window_extent(renderer=renderer)
                bbox_patch = obj.get_bbox_patch()
                if bbox_patch is not None:
                    obj.update_bbox_position_size(renderer)
                    bbox = Bbox.union([bbox, bbox_patch.get_window_extent(renderer=renderer)])
                _append_valid_box(chunks, float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1))
            elif hasattr(obj, "get_window_extent"):
                bbox = obj.get_window_extent(renderer=renderer)
                _append_valid_box(chunks, float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1))
        except Exception:
            continue

    if not chunks:
        return np.empty((0, 4), dtype=np.float64)
    if len(chunks) == 1:
        return np.ascontiguousarray(chunks[0], dtype=np.float64)
    return np.ascontiguousarray(np.vstack(chunks), dtype=np.float64)


def _create_arrow_patch(
    axes: Any,
    seg_axes: np.ndarray,
    arrow_kw: dict[str, Any],
) -> FancyArrowPatch:
    """Create a ``FancyArrowPatch`` from label edge ``seg_axes[1]`` to anchor ``seg_axes[0]``."""
    pos_a = (float(seg_axes[1, 0]), float(seg_axes[1, 1]))
    pos_b = (float(seg_axes[0, 0]), float(seg_axes[0, 1]))
    patch = FancyArrowPatch(
        posA=pos_a,
        posB=pos_b,
        transform=axes.transAxes,
        **arrow_kw,
    )
    axes.add_patch(patch)
    return patch


def _sync_arrow_patches(
    axes: Any,
    existing_result: RepelLabelSet,
    leader_segs_axes: np.ndarray,
    arrow_kw: dict[str, Any],
) -> None:
    """Update ``FancyArrowPatch`` connectors in place during a dynamic refresh."""
    n_needed = int(len(leader_segs_axes))
    existing = existing_result.arrows
    n_existing = len(existing)
    n_reuse = min(n_needed, n_existing)

    for k in range(n_reuse):
        seg = leader_segs_axes[k]
        existing[k].set_positions(
            (float(seg[1, 0]), float(seg[1, 1])),
            (float(seg[0, 0]), float(seg[0, 1])),
        )
        existing[k].set_visible(existing_result._visible)

    if n_needed < n_existing:
        for patch in existing[n_needed:]:
            try:
                patch.remove()
            except (ValueError, NotImplementedError):
                pass
        del existing[n_needed:]
    elif n_needed > n_existing:
        extra_kw = dict(arrow_kw)
        if existing_result._zorder_override is not None:
            extra_kw["zorder"] = existing_result._zorder_override - 0.5
        for k in range(n_existing, n_needed):
            patch = _create_arrow_patch(axes, leader_segs_axes[k], extra_kw)
            patch.set_visible(existing_result._visible)
            if existing_result._clip_path is not None:
                c_path, c_tf = existing_result._clip_path
                patch.set_clip_on(True)
                patch.set_clip_path(c_path, c_tf)
            existing.append(patch)


def _can_place_in_data_coords(axes: Any) -> bool:
    """Return whether linear axes data coordinates can represent display positions cleanly."""
    return (
        not hasattr(axes, "projection")
        and getattr(axes, "name", "") != "polar"
        and axes.get_xscale() == "linear"
        and axes.get_yscale() == "linear"
    )


def _apply_repelled_text_positions(
    axes: Any,
    active_specs: list[_TextAnchorSpec],
    solved_centers: np.ndarray,
    offsets: np.ndarray,
) -> None:
    """Update Matplotlib Text artist positions using data coords on linear axes or transAxes otherwise."""
    if not active_specs:
        return

    targets_disp = solved_centers + offsets
    use_data = _can_place_in_data_coords(axes)
    data_coords = None
    if use_data:
        cand_data = _display_points_to_data(axes.transData, targets_disp)
        if cand_data is not None and np.all(np.isfinite(cand_data)):
            try:
                check_disp = np.asarray(axes.transData.transform(cand_data), dtype=np.float64)
            except Exception:
                check_disp = None
            if check_disp is not None and np.allclose(
                check_disp, targets_disp, atol=_INV_ROUNDTRIP_TOL_PX, rtol=0.0
            ):
                data_coords = cand_data

    if data_coords is not None:
        for idx, spec in enumerate(active_specs):
            spec.artist.set_transform(axes.transData)
            spec.artist.set_position((float(data_coords[idx, 0]), float(data_coords[idx, 1])))
        return

    axes_coords = _display_points_to_data(axes.transAxes, targets_disp)
    if axes_coords is None:
        return
    for idx, spec in enumerate(active_specs):
        spec.artist.set_transform(axes.transAxes)
        spec.artist.set_position((float(axes_coords[idx, 0]), float(axes_coords[idx, 1])))


def _build_text_specs_from_coordinates(
    axes: Any,
    x: Any,
    y: Any,
    labels: Any,
    *,
    data_transform: Any,
    text_kwargs: dict[str, Any] | None,
) -> list[_TextAnchorSpec]:
    """Create Text artists at temporary axes coords and record original anchor specs."""
    x_arr = _filled_float_array(x)
    y_arr = _filled_float_array(y)
    label_list = list(labels)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.shape != y_arr.shape or x_arr.size != len(label_list):
        raise ValueError(
            "x, y, and labels must have matching 1D lengths "
            f"(got {x_arr.shape}, {y_arr.shape}, {len(label_list)})"
        )

    base_kw: dict[str, Any] = {
        "ha": "center",
        "va": "center",
        "zorder": 5.0,
    }
    if text_kwargs:
        base_kw.update(text_kwargs)
    # Place newly created texts cleanly inside axes during measurement,
    # then solver repositions them relative to their true transformed anchors.
    user_transform = base_kw.pop("transform", None)
    effective_transform = user_transform if user_transform is not None else data_transform
    if _is_cartopy_crs_like(effective_transform):
        effective_transform = effective_transform._as_mpl_transform(axes)

    specs: list[_TextAnchorSpec] = []
    for idx, lbl in enumerate(label_list):
        artist = axes.text(0.5, 0.5, str(lbl), transform=axes.transAxes, **base_kw)
        specs.append(
            _TextAnchorSpec(
                artist=artist,
                anchor_x=float(x_arr[idx]),
                anchor_y=float(y_arr[idx]),
                anchor_transform=effective_transform,
                orig_visible=bool(artist.get_visible()),
            )
        )
    return specs


def _build_text_specs_from_artists(
    axes: Any,
    texts: Any,
    *,
    transform_override: Any,
) -> list[_TextAnchorSpec]:
    """Snapshot original anchors and transforms for existing Matplotlib Text artists."""
    text_list = list(texts)
    resolved_override = transform_override
    if _is_cartopy_crs_like(resolved_override):
        resolved_override = resolved_override._as_mpl_transform(axes)

    specs: list[_TextAnchorSpec] = []
    for item in text_list:
        if not isinstance(item, Text):
            raise TypeError(f"Expected matplotlib.text.Text instances, got {type(item).__name__!r}")
        if item.axes is not None and item.axes is not axes:
            raise ValueError("All Text artists must belong to the target axes")
        pos = item.get_position()
        anchor_transform = resolved_override if resolved_override is not None else item.get_transform()
        specs.append(
            _TextAnchorSpec(
                artist=item,
                anchor_x=float(pos[0]),
                anchor_y=float(pos[1]),
                anchor_transform=anchor_transform,
                orig_visible=bool(item.get_visible()),
            )
        )
    return specs


def _solve_and_update_layout(
    axes: Any,
    specs: list[_TextAnchorSpec],
    *,
    padding_pt: float,
    point_padding_pt: float,
    avoid_points: bool,
    extra_obstacles_xy: np.ndarray,
    obstacle_transform: Any,
    obstacle_objects: tuple[Any, ...],
    only_move_masks: dict[str, str],
    arrowprops: dict[str, Any] | None,
    ensure_inside_axes: bool,
    leader_lines: bool,
    leader_min_dist_pt: float,
    leader_kwargs: dict[str, Any] | None,
    max_iter: int,
    force_repel: float,
    force_pull: float,
    xlim_pad_pt: float,
    ylim_pad_pt: float,
    seed_val: int,
    solver_extra: dict[str, float | int],
    rebuild: Any = None,
    existing_result: RepelLabelSet | None = None,
    renderer: Any = None,
) -> RepelLabelSet:
    """Solve display-pixel repulsion and apply positions + leader lines to artists."""
    axes.apply_aspect()
    active_renderer = _resolve_renderer(axes, renderer)
    ax_bbox = axes.get_window_extent(renderer=active_renderer)
    fig = axes.get_figure()
    dpi = float(fig.dpi) if fig is not None else _DEFAULT_DPI
    px_per_pt = dpi * _PT_TO_IN

    n_total = len(specs)
    anchor_disp = _safe_transform_grouped(
        [spec.anchor_transform for spec in specs],
        [(spec.anchor_x, spec.anchor_y) for spec in specs],
    )

    active_indices: list[int] = []
    active_mask: list[bool] = []
    result_visible = existing_result._visible if existing_result is not None else True
    for idx, spec in enumerate(specs):
        is_valid = bool(
            spec.orig_visible and np.isfinite(anchor_disp[idx, 0]) and np.isfinite(anchor_disp[idx, 1])
        )
        active_mask.append(is_valid)
        if is_valid:
            spec.artist.set_visible(result_visible)
            active_indices.append(idx)
        else:
            spec.artist.set_visible(False)

    n_active = len(active_indices)
    solved_all = np.full((n_total, 2), np.nan, dtype=np.float64)
    leader_segs_axes = np.empty((0, 2, 2), dtype=np.float64)
    overlaps = 0
    point_overlaps = 0
    iterations = 0

    viewport_valid = (
        np.isfinite(ax_bbox.x0)
        and np.isfinite(ax_bbox.y0)
        and np.isfinite(ax_bbox.x1)
        and np.isfinite(ax_bbox.y1)
        and float(ax_bbox.width) > 0.0
        and float(ax_bbox.height) > 0.0
    )

    if n_active > 0 and viewport_valid:
        active_specs = [specs[idx] for idx in active_indices]
        active_anchors = np.ascontiguousarray(anchor_disp[active_indices], dtype=np.float64)
        active_text_transforms: list[Any] = []
        active_text_coords: list[tuple[float, float]] = []
        for spec in active_specs:
            active_text_transforms.append(spec.artist.get_transform())
            pos = spec.artist.get_position()
            try:
                active_text_coords.append((float(pos[0]), float(pos[1])))
            except Exception:
                active_text_coords.append((np.nan, np.nan))
        active_text_pos_disp = _safe_transform_grouped(active_text_transforms, active_text_coords)
        fallback_center_disp: np.ndarray | None = None
        if not np.all(np.isfinite(active_text_pos_disp)):
            fallback_center_disp = np.asarray(
                axes.transAxes.transform(np.asarray([[0.5, 0.5]], dtype=np.float64)),
                dtype=np.float64,
            )[0]

        box_sizes = np.empty((n_active, 2), dtype=np.float64)
        offsets = np.empty((n_active, 2), dtype=np.float64)
        for local_i, spec in enumerate(active_specs):
            bw, bh, ox, oy = _measure_text_box_and_offset(
                axes,
                spec.artist,
                active_renderer,
                pos_disp=active_text_pos_disp[local_i],
                fallback_center_disp=fallback_center_disp,
            )
            box_sizes[local_i, 0] = bw
            box_sizes[local_i, 1] = bh
            offsets[local_i, 0] = ox
            offsets[local_i, 1] = oy

        obs_parts: list[np.ndarray] = []
        if avoid_points:
            obs_parts.append(active_anchors)
        if extra_obstacles_xy.size > 0:
            extra_disp = _safe_transform_points(obstacle_transform, extra_obstacles_xy)
            finite_obs = np.isfinite(extra_disp[:, 0]) & np.isfinite(extra_disp[:, 1])
            if np.any(finite_obs):
                obs_parts.append(extra_disp[finite_obs])
        obstacles_disp = (
            np.ascontiguousarray(np.vstack(obs_parts), dtype=np.float64)
            if obs_parts
            else np.empty((0, 2), dtype=np.float64)
        )
        cull_bbox: tuple[float, float, float, float] | None = None
        if ensure_inside_axes:
            pad_px = max(float(point_padding_pt), float(padding_pt)) * px_per_pt + 4.0
            cull_bbox = (
                float(ax_bbox.x0) - pad_px,
                float(ax_bbox.y0) - pad_px,
                float(ax_bbox.x1) + pad_px,
                float(ax_bbox.y1) + pad_px,
            )
        obstacle_boxes_disp = _extract_object_obstacle_boxes(
            obstacle_objects,
            active_renderer,
            px_per_pt,
            viewport_bbox=cull_bbox,
        )

        positions, leader_segs_px, _, overlaps, point_overlaps, iterations = _rs_solve_repel_labels(
            active_anchors,
            box_sizes,
            float(ax_bbox.x0),
            float(ax_bbox.y0),
            float(ax_bbox.x1),
            float(ax_bbox.y1),
            obstacles=obstacles_disp if obstacles_disp.size > 0 else None,
            obstacle_boxes=obstacle_boxes_disp if obstacle_boxes_disp.size > 0 else None,
            max_iter=int(max_iter),
            force_repel=float(force_repel),
            force_pull=float(force_pull),
            padding_px=float(padding_pt) * px_per_pt,
            point_padding_px=float(point_padding_pt) * px_per_pt,
            xlim_pad_px=float(xlim_pad_pt) * px_per_pt,
            ylim_pad_px=float(ylim_pad_pt) * px_per_pt,
            leader_min_dist_px=float(leader_min_dist_pt) * px_per_pt,
            leader_inset_px=float(solver_extra["leader_inset_pt"]) * px_per_pt,
            seed=int(seed_val),
            init_offset_x_px=float(solver_extra["init_offset_x_pt"]) * px_per_pt,
            init_offset_y_px=float(solver_extra["init_offset_y_pt"]) * px_per_pt,
            overlap_push_gain=float(solver_extra["overlap_push_gain"]),
            overlap_push_bias_px=float(solver_extra["overlap_push_bias_pt"]) * px_per_pt,
            max_step_px=float(solver_extra["max_step_pt"]) * px_per_pt,
            spring_decay_frac=float(solver_extra["spring_decay_frac"]),
            early_stop_min_iter=int(solver_extra["early_stop_min_iter"]),
            settle_eps_px=float(solver_extra["settle_eps_pt"]) * px_per_pt,
            broadphase_threshold=int(solver_extra["broadphase_threshold"]),
            fallback_rings=int(solver_extra["fallback_rings"]),
            fallback_angles=int(solver_extra["fallback_angles"]),
            fallback_min_radius_px=float(solver_extra["fallback_min_radius_pt"]) * px_per_pt,
            fallback_max_radius_px=float(solver_extra["fallback_max_radius_pt"]) * px_per_pt,
            momentum=float(solver_extra["momentum"]),
            bias_min_frac=float(solver_extra["bias_min_frac"]),
            stall_patience=int(solver_extra["stall_patience"]),
            ensure_inside_axes=bool(ensure_inside_axes),
            move_text=only_move_masks["text"],
            move_static=only_move_masks["static"],
            move_explode=only_move_masks["explode"],
            move_pull=only_move_masks["pull"],
        )
        solved_centers = np.asarray(positions, dtype=np.float64)
        solved_all[active_indices] = solved_centers
        _apply_repelled_text_positions(axes, active_specs, solved_centers, offsets)

        if leader_lines and len(leader_segs_px) > 0:
            segs_axes = _display_points_to_data(
                axes.transAxes,
                np.asarray(leader_segs_px, dtype=np.float64).reshape(-1, 2),
            )
            if segs_axes is not None:
                leader_segs_axes = np.asarray(segs_axes, dtype=np.float64).reshape(-1, 2, 2)

    min_zorder = min((float(spec.artist.get_zorder()) for spec in specs), default=5.0)
    arrow_kw = (
        _prepare_arrow_patch_kwargs(arrowprops, min_zorder - 0.5, ensure_inside_axes)
        if arrowprops is not None
        else None
    )

    if existing_result is not None:
        if arrow_kw is not None and leader_lines:
            _sync_arrow_patches(axes, existing_result, leader_segs_axes, arrow_kw)
        elif existing_result.leaders is not None:
            existing_result.leaders.set_segments(leader_segs_axes)
        existing_result.overlaps = int(overlaps)
        existing_result.point_overlaps = int(point_overlaps)
        existing_result.iterations = int(iterations)
        existing_result.positions = solved_all
        existing_result._active_mask = active_mask
        return existing_result

    leaders_lc = None
    arrow_patches: list[FancyArrowPatch] = []
    if leader_lines:
        if arrow_kw is not None:
            arrow_patches = [_create_arrow_patch(axes, seg, arrow_kw) for seg in leader_segs_axes]
        else:
            lc_kw = _prepare_leader_collection_kwargs(leader_kwargs, min_zorder - 0.5)
            leaders_lc = mcollections.LineCollection(
                list(leader_segs_axes),
                transform=axes.transAxes,
                **lc_kw,
            )
            leaders_lc.set_clip_on(bool(ensure_inside_axes))
            axes.add_collection(leaders_lc, autolim=False)

    hook_transform = specs[0].anchor_transform if specs else obstacle_transform
    connector_zorders: list[float] = [min_zorder]
    if leaders_lc is not None:
        connector_zorders.append(float(leaders_lc.get_zorder()))
    if arrow_kw is not None:
        connector_zorders.append(float(arrow_kw["zorder"]))
    hook_zorder = min(connector_zorders) - 1.0
    refresh_hook = _DynamicRefreshHook(zorder=hook_zorder)
    axes.add_artist(refresh_hook)

    result = RepelLabelSet(
        axes=axes,
        texts=[spec.artist for spec in specs],
        leaders=leaders_lc,
        arrows=arrow_patches,
        overlaps=overlaps,
        point_overlaps=point_overlaps,
        iterations=iterations,
        positions=solved_all,
        active_mask=active_mask,
        refresh_hook=refresh_hook,
    )
    if rebuild is None:
        rebuild = partial(
            _solve_and_update_layout,
            axes,
            specs,
            padding_pt=padding_pt,
            point_padding_pt=point_padding_pt,
            avoid_points=avoid_points,
            extra_obstacles_xy=extra_obstacles_xy,
            obstacle_transform=obstacle_transform,
            obstacle_objects=obstacle_objects,
            only_move_masks=only_move_masks,
            arrowprops=arrowprops,
            ensure_inside_axes=ensure_inside_axes,
            leader_lines=leader_lines,
            leader_min_dist_pt=leader_min_dist_pt,
            leader_kwargs=leader_kwargs,
            max_iter=max_iter,
            force_repel=force_repel,
            force_pull=force_pull,
            xlim_pad_pt=xlim_pad_pt,
            ylim_pad_pt=ylim_pad_pt,
            seed_val=seed_val,
            solver_extra=solver_extra,
        )
    geometry = _DynamicGeometry(result, hook_transform, rebuild, pass_renderer=True)
    refresh_hook.geometry = geometry
    result._geometry = geometry
    return result


def _repel_labels_impl(
    axes: Any,
    *,
    x: Any = None,
    y: Any = None,
    labels: Any = None,
    texts: Any = None,
    transform: Any = None,
    padding_pt: float = 2.0,
    point_padding_pt: float = 4.0,
    avoid_points: bool = True,
    avoid_xy: Any = None,
    objects: Any = None,
    only_move: Mapping[str, str] | None = None,
    arrowprops: Mapping[str, Any] | None = None,
    ensure_inside_axes: bool = True,
    expand_axes: bool | float | tuple[float, float] | None = None,
    leader_lines: bool = True,
    leader_min_dist_pt: float = 6.0,
    leader_kwargs: dict[str, Any] | None = None,
    max_iter: int = 800,
    force_repel: float = 1.0,
    force_pull: float = 0.02,
    xlim_pad_pt: float = 3.0,
    ylim_pad_pt: float = 3.0,
    seed: int | None = 0,
    text_kwargs: dict[str, Any] | None = None,
    solver_overrides: dict[str, Any] | None = None,
) -> RepelLabelSet:
    """Validate arguments, create/snapshot Text artists, and execute initial label repulsion."""
    padding_val = _resolve_nonneg_float(padding_pt, "padding_pt")
    point_pad_val = _resolve_nonneg_float(point_padding_pt, "point_padding_pt")
    xlim_pad_val = _resolve_nonneg_float(xlim_pad_pt, "xlim_pad_pt")
    ylim_pad_val = _resolve_nonneg_float(ylim_pad_pt, "ylim_pad_pt")
    leader_min_val = _resolve_nonneg_float(leader_min_dist_pt, "leader_min_dist_pt")
    force_repel_val = _resolve_nonneg_float(force_repel, "force_repel")
    force_pull_val = _resolve_nonneg_float(force_pull, "force_pull")
    max_iter_val = _resolve_nonneg_int(max_iter, "max_iter")
    seed_val = _resolve_seed(seed)
    only_move_masks = _resolve_only_move(only_move)
    expand_factors = _resolve_expand_axes(expand_axes)
    resolved_arrowprops = _resolve_arrowprops(arrowprops)
    obstacle_objects = _coerce_objects(objects)

    extra_in = dict(solver_overrides) if solver_overrides is not None else {}
    init_offset_x_pt = _resolve_nonneg_float(extra_in.pop("init_offset_x_pt", 12.0), "init_offset_x_pt")
    init_offset_y_pt = _resolve_nonneg_float(extra_in.pop("init_offset_y_pt", 10.0), "init_offset_y_pt")
    overlap_push_gain = _resolve_positive_float(extra_in.pop("overlap_push_gain", 0.75), "overlap_push_gain")
    overlap_push_bias_pt = _resolve_nonneg_float(
        extra_in.pop("overlap_push_bias_pt", 0.5), "overlap_push_bias_pt"
    )
    max_step_pt = _resolve_positive_float(extra_in.pop("max_step_pt", 14.0), "max_step_pt")
    raw_decay = extra_in.pop("spring_decay_frac", 0.125)
    if isinstance(raw_decay, (bool, np.bool_)) or raw_decay is None:
        raise ValueError("spring_decay_frac must be finite and in (0, 1]")
    spring_decay_frac = float(raw_decay)
    if not np.isfinite(spring_decay_frac) or spring_decay_frac <= 0.0 or spring_decay_frac > 1.0:
        raise ValueError("spring_decay_frac must be finite and in (0, 1]")
    early_stop_min_iter = _resolve_nonneg_int(extra_in.pop("early_stop_min_iter", 10), "early_stop_min_iter")
    settle_eps_pt = _resolve_nonneg_float(extra_in.pop("settle_eps_pt", 0.15), "settle_eps_pt")
    broadphase_threshold = _resolve_nonneg_int(
        extra_in.pop("broadphase_threshold", 32), "broadphase_threshold"
    )
    if broadphase_threshold < 1:
        raise ValueError("broadphase_threshold must be >= 1")
    fallback_rings = _resolve_nonneg_int(extra_in.pop("fallback_rings", 20), "fallback_rings")
    fallback_angles = _resolve_nonneg_int(extra_in.pop("fallback_angles", 32), "fallback_angles")
    fallback_min_radius_pt = _resolve_positive_float(
        extra_in.pop("fallback_min_radius_pt", 12.0), "fallback_min_radius_pt"
    )
    fallback_max_radius_pt = _resolve_positive_float(
        extra_in.pop("fallback_max_radius_pt", 240.0), "fallback_max_radius_pt"
    )
    if fallback_max_radius_pt < fallback_min_radius_pt:
        raise ValueError("fallback_max_radius_pt must be >= fallback_min_radius_pt")
    leader_inset_pt = _resolve_nonneg_float(extra_in.pop("leader_inset_pt", 1.0), "leader_inset_pt")
    momentum = _resolve_nonneg_float(extra_in.pop("momentum", 0.4), "momentum")
    if momentum >= 1.0:
        raise ValueError("momentum must be finite and in [0, 1)")
    bias_min_frac = _resolve_positive_float(extra_in.pop("bias_min_frac", 0.05), "bias_min_frac")
    if bias_min_frac > 1.0:
        raise ValueError("bias_min_frac must be finite and in (0, 1]")
    stall_patience = _resolve_nonneg_int(extra_in.pop("stall_patience", 20), "stall_patience")

    if extra_in:
        unknown = ", ".join(sorted(extra_in))
        raise TypeError(f"Unsupported solver keyword argument(s): {unknown}")

    solver_extra: dict[str, float | int] = {
        "init_offset_x_pt": init_offset_x_pt,
        "init_offset_y_pt": init_offset_y_pt,
        "overlap_push_gain": overlap_push_gain,
        "overlap_push_bias_pt": overlap_push_bias_pt,
        "max_step_pt": max_step_pt,
        "spring_decay_frac": spring_decay_frac,
        "early_stop_min_iter": early_stop_min_iter,
        "settle_eps_pt": settle_eps_pt,
        "broadphase_threshold": broadphase_threshold,
        "fallback_rings": fallback_rings,
        "fallback_angles": fallback_angles,
        "fallback_min_radius_pt": fallback_min_radius_pt,
        "fallback_max_radius_pt": fallback_max_radius_pt,
        "leader_inset_pt": leader_inset_pt,
        "momentum": momentum,
        "bias_min_frac": bias_min_frac,
        "stall_patience": stall_patience,
    }

    base_data_transform = (
        transform._as_mpl_transform(axes)
        if _is_cartopy_crs_like(transform)
        else (transform if transform is not None else axes.transData)
    )

    warned = False
    if texts is not None:
        specs = _build_text_specs_from_artists(
            axes,
            texts,
            transform_override=transform,
        )
        if transform is None:
            transdata_specs = [
                spec
                for spec in specs
                if spec.anchor_transform is axes.transData or spec.anchor_transform == axes.transData
            ]
            if transdata_specs:
                warned = _warn_if_missing_geoaxes_transform(
                    axes,
                    [spec.anchor_x for spec in transdata_specs],
                    [spec.anchor_y for spec in transdata_specs],
                    transform,
                    func_name="repel_labels",
                    stacklevel=3,
                )
    else:
        if transform is None:
            warned = _warn_if_missing_geoaxes_transform(
                axes,
                x,
                y,
                transform,
                func_name="repel_labels",
                stacklevel=3,
            )
        specs = _build_text_specs_from_coordinates(
            axes,
            x,
            y,
            labels,
            data_transform=base_data_transform,
            text_kwargs=text_kwargs,
        )

    extra_obstacles_xy = _coerce_obstacle_points(avoid_xy)
    if transform is None and not warned and extra_obstacles_xy.shape[0] > 0:
        _warn_if_missing_geoaxes_transform(
            axes,
            extra_obstacles_xy[:, 0],
            extra_obstacles_xy[:, 1],
            transform,
            func_name="repel_labels",
            stacklevel=3,
        )
    _apply_expand_axes(axes, expand_factors)

    return _solve_and_update_layout(
        axes,
        specs,
        padding_pt=padding_val,
        point_padding_pt=point_pad_val,
        avoid_points=bool(avoid_points),
        extra_obstacles_xy=extra_obstacles_xy,
        obstacle_transform=base_data_transform,
        obstacle_objects=obstacle_objects,
        only_move_masks=only_move_masks,
        arrowprops=resolved_arrowprops,
        ensure_inside_axes=bool(ensure_inside_axes),
        leader_lines=bool(leader_lines),
        leader_min_dist_pt=leader_min_val,
        leader_kwargs=leader_kwargs,
        max_iter=max_iter_val,
        force_repel=force_repel_val,
        force_pull=force_pull_val,
        xlim_pad_pt=xlim_pad_val,
        ylim_pad_pt=ylim_pad_val,
        seed_val=seed_val,
        solver_extra=solver_extra,
    )
