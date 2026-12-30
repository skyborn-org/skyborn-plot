"""Force-directed label repulsion engine and dynamic Matplotlib artist binding."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import matplotlib.collections as mcollections
import numpy as np
from matplotlib.text import Text
from matplotlib.transforms import Bbox

from .._artists.dynamic import _DynamicGeometry, _DynamicRefreshHook
from .._plot_rs.repel import solve_repel_labels as _rs_solve_repel_labels
from .._shared.axes import _is_cartopy_crs_like
from .._shared.coords import _filled_float_array, _warn_if_missing_geoaxes_transform
from .geometry import _display_points_to_data
from .result import RepelLabelSet

_PT_TO_IN = 1.0 / 72.0
_DEFAULT_DPI = 100.0
_INV_ROUNDTRIP_TOL_PX = 0.1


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
    for idx, spec in enumerate(specs):
        is_valid = bool(
            spec.orig_visible and np.isfinite(anchor_disp[idx, 0]) and np.isfinite(anchor_disp[idx, 1])
        )
        active_mask.append(is_valid)
        if is_valid:
            spec.artist.set_visible(True)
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

        positions, leader_segs_px, _, overlaps, point_overlaps, iterations = _rs_solve_repel_labels(
            active_anchors,
            box_sizes,
            float(ax_bbox.x0),
            float(ax_bbox.y0),
            float(ax_bbox.x1),
            float(ax_bbox.y1),
            obstacles=obstacles_disp if obstacles_disp.size > 0 else None,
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

    if existing_result is not None:
        if existing_result.leaders is not None:
            existing_result.leaders.set_segments(leader_segs_axes)
        existing_result.overlaps = int(overlaps)
        existing_result.point_overlaps = int(point_overlaps)
        existing_result.iterations = int(iterations)
        existing_result.positions = solved_all
        existing_result._active_mask = active_mask
        return existing_result

    min_zorder = min((float(spec.artist.get_zorder()) for spec in specs), default=5.0)
    leaders_lc = None
    if leader_lines:
        lc_kw = _prepare_leader_collection_kwargs(leader_kwargs, min_zorder - 0.5)
        leaders_lc = mcollections.LineCollection(
            list(leader_segs_axes),
            transform=axes.transAxes,
            **lc_kw,
        )
        leaders_lc.set_clip_on(True)
        axes.add_collection(leaders_lc, autolim=False)

    hook_transform = specs[0].anchor_transform if specs else obstacle_transform
    hook_zorder = (
        min(min_zorder, float(leaders_lc.get_zorder())) if leaders_lc is not None else min_zorder
    ) - 1.0
    refresh_hook = _DynamicRefreshHook(zorder=hook_zorder)
    axes.add_artist(refresh_hook)

    result = RepelLabelSet(
        axes=axes,
        texts=[spec.artist for spec in specs],
        leaders=leaders_lc,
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

    if texts is not None:
        specs = _build_text_specs_from_artists(
            axes,
            texts,
            transform_override=transform,
        )
    else:
        if transform is None:
            _warn_if_missing_geoaxes_transform(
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

    return _solve_and_update_layout(
        axes,
        specs,
        padding_pt=padding_val,
        point_padding_pt=point_pad_val,
        avoid_points=bool(avoid_points),
        extra_obstacles_xy=extra_obstacles_xy,
        obstacle_transform=base_data_transform,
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
