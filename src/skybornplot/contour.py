"""Contour plotting helpers."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal, overload

import contourpy
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import numpy.ma as ma
from contourpy import FillType
from matplotlib.collections import Collection, LineCollection, PathCollection, PolyCollection
from matplotlib.contour import ContourSet, QuadContourSet

from ._adapters.grid_prepare import _append_cyclic_rectilinear_grid
from ._core.contour_arrows import (
    _add_contour_arrows,
    _arrow_contour_label_positions,
    _uses_projected_paths,
    _validate_contour_direction,
    _validate_non_negative_float,
    _validate_positive_float,
    _validate_positive_int,
)
from ._core.contour_proxy import _install_contour_proxy_hooks
from ._shared.axes import _looks_like_axes
from ._shared.coords import (
    _is_geographic_transform,
    _is_xarray_dataarray,
    _resolve_dataarray_2d_coords,
    _warn_if_missing_geoaxes_transform,
)

if TYPE_CHECKING:  # pragma: no cover
    import xarray as xr  # pragma: no cover
    from matplotlib.axes import Axes  # pragma: no cover
    from matplotlib.text import Text  # pragma: no cover

__all__ = ["arrow_contour", "arrow_contour_clabel", "shadow_contourf"]


class _PrecomputedQuadContourSet(QuadContourSet):
    """QuadContourSet variant backed by already-computed contour polygons."""

    def _process_args(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return getattr(ContourSet, "_process_args")(self, *args, **kwargs)


@dataclass(frozen=True)
class _ContourpyCall:
    x: np.ndarray
    y: np.ndarray
    z: ma.MaskedArray
    levels_arg: Any = None


@dataclass(frozen=True)
class _ContourpyInput:
    x: np.ndarray
    y: np.ndarray
    z: ma.MaskedArray
    levels: np.ndarray


_CONTOURPY_FALLBACK_KWARGS = frozenset({"data", "filled", "locator", "transform_first"})


def _validate_shadow_offset(
    offset: tuple[float, float] | list[float],
) -> tuple[float, float]:
    try:
        dx, dy = offset
    except (TypeError, ValueError) as exc:
        raise ValueError("shadow_offset must be a two-item (x, y) sequence") from exc
    dx_f, dy_f = float(dx), float(dy)
    if not (np.isfinite(dx_f) and np.isfinite(dy_f)):
        raise ValueError("shadow_offset values must be finite")
    return dx_f, dy_f


def _normalize_shadow_backend(value: Any, name: str) -> str:
    backend = str(value).strip().lower()
    aliases = {
        "standard": "standard",
        "matplotlib": "standard",
        "fast": "fast",
        "contourpy": "fast",
        "auto": "auto",
    }
    if backend not in aliases:
        raise ValueError(f"{name} must be one of: 'standard', 'fast', or 'auto'")
    return aliases[backend]


def _gaussian_blur_2d_fallback(
    image: np.ndarray,
    *,
    sigma: float,
    mode: str = "constant",
    cval: float = 0.0,
    truncate: float = 4.0,
) -> np.ndarray:
    """Separable 2D Gaussian blur fallback with constant padding and float32 output."""
    arr = np.ascontiguousarray(image, dtype=np.float32)
    sigma_f = float(sigma)
    if arr.size == 0 or not np.isfinite(sigma_f) or sigma_f <= 0.0:
        return arr.copy()

    radius = int(truncate * sigma_f + 0.5)
    if radius <= 0:
        return arr.copy()

    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma_f) ** 2)
    kernel /= kernel.sum()
    kernel32 = kernel.astype(np.float32)

    pad_value = float(cval)
    padded_x = np.pad(
        arr,
        ((0, 0), (radius, radius)),
        mode="constant",
        constant_values=pad_value,
    )
    windows_x = np.lib.stride_tricks.sliding_window_view(padded_x, window_shape=kernel32.size, axis=1)
    blurred_x = np.ascontiguousarray(windows_x @ kernel32, dtype=np.float32)

    padded_y = np.pad(
        blurred_x.T,
        ((0, 0), (radius, radius)),
        mode="constant",
        constant_values=pad_value,
    )
    windows_y = np.lib.stride_tricks.sliding_window_view(padded_y, window_shape=kernel32.size, axis=1)
    blurred = np.ascontiguousarray((windows_y @ kernel32).T, dtype=np.float32)
    return blurred


def _get_native_blur_shadow_rgba() -> Any:
    try:
        from .contour_core import blur_shadow_rgba

        return blur_shadow_rgba
    except ImportError:
        return None


def _axes_cache_key(ax: Any) -> Any:
    if ax is None:
        return None
    xlim = ax.get_xlim() if hasattr(ax, "get_xlim") else None
    ylim = ax.get_ylim() if hasattr(ax, "get_ylim") else None
    bbox = getattr(ax, "bbox", None)
    bounds = tuple(float(v) for v in bbox.bounds) if bbox is not None and hasattr(bbox, "bounds") else None
    return (
        (float(xlim[0]), float(xlim[1])) if xlim is not None else None,
        (float(ylim[0]), float(ylim[1])) if ylim is not None else None,
        bounds,
    )


def _blur_filter_factory(sigma_points: float, color: Any = None, *, ax: Any = None):
    if not np.isfinite(sigma_points) or sigma_points <= 0:
        return None

    shadow_rgb: np.ndarray | None = None
    shadow_rgb_tuple: tuple[float, float, float] | None = None
    if color is not None:
        try:
            shadow_rgb = np.asarray(mcolors.to_rgb(color), dtype=np.float32)
            shadow_rgb_tuple = (
                float(shadow_rgb[0]),
                float(shadow_rgb[1]),
                float(shadow_rgb[2]),
            )
        except ValueError:
            shadow_rgb = None
            shadow_rgb_tuple = None

    gaussian_filter_fn: Any = None
    # Bounded cache for the active (shape, dpi, axes_bounds) key:
    # (cache_key, {digest: (out, ox, oy)}) with at most 2 digests per key
    # to avoid ping-pong when Matplotlib's PathCollection triggers agg_filter twice.
    cache_state: tuple[Any, dict[Any, tuple[np.ndarray, int, int]]] | None = None

    def _blur_filter(image, dpi):
        nonlocal gaussian_filter_fn, cache_state
        dpi_f = float(dpi)
        sigma_pixels = sigma_points * dpi_f / 72.0
        if not np.isfinite(sigma_pixels) or sigma_pixels <= 0.0 or image.size == 0:
            return image, 0, 0

        cache_key = (image.shape, dpi_f, _axes_cache_key(ax))
        active_entries = cache_state[1] if (cache_state is not None and cache_state[0] == cache_key) else None

        native_blur = _get_native_blur_shadow_rgba()
        if native_blur is not None:
            cached_digest: int | None = None
            if active_entries:
                if len(active_entries) == 1:
                    only_key = next(iter(active_entries))
                    if isinstance(only_key, int):
                        cached_digest = only_key
                else:
                    # Peek the least-recently-used entry first (alternating D1 -> D2 -> D1 -> D2).
                    first_key = next(iter(active_entries))
                    if isinstance(first_key, int):
                        cached_digest = first_key
            result = native_blur(
                image,
                sigma_pixels,
                color_rgb=shadow_rgb_tuple,
                truncate=4.0,
                cached_digest=cached_digest,
            )
            if result is None:
                cache_state = None
                return image, 0, 0
            out, ox, oy, digest = result
            if out is None and active_entries is not None and digest in active_entries:
                hit = active_entries.pop(digest)
                active_entries[digest] = hit
                return hit
            if active_entries is not None and digest in active_entries:
                hit = active_entries.pop(digest)
                active_entries[digest] = hit
                return hit
            entry = (out, int(ox), int(oy))
            if active_entries is None:
                cache_state = (cache_key, {digest: entry})
            else:
                if len(active_entries) >= 2:
                    active_entries.pop(next(iter(active_entries)))
                active_entries[digest] = entry
            return entry

        if gaussian_filter_fn is None:
            try:
                from scipy.ndimage import gaussian_filter

                gaussian_filter_fn = gaussian_filter
            except ImportError:
                gaussian_filter_fn = _gaussian_blur_2d_fallback

        alpha = image[..., 3]
        row_mask = np.any(alpha > 0.0, axis=1)
        if not bool(np.any(row_mask)):
            cache_state = None
            return image, 0, 0
        col_mask = np.any(alpha > 0.0, axis=0)

        h, w = alpha.shape
        r0 = int(np.argmax(row_mask))
        r1 = int(h - np.argmax(row_mask[::-1]))
        c0 = int(np.argmax(col_mask))
        c1 = int(w - np.argmax(col_mask[::-1]))

        pad = int(np.ceil(4.0 * sigma_pixels))
        y0 = max(0, r0 - pad)
        y1 = min(h, r1 + pad)
        x0 = max(0, c0 - pad)
        x1 = min(w, c1 + pad)

        alpha_crop = np.ascontiguousarray(alpha[y0:y1, x0:x1], dtype=np.float32)
        rgb = shadow_rgb
        if rgb is None:
            nz_cols = np.flatnonzero(alpha[r0] > 0.0)
            rgb = np.asarray(image[r0, int(nz_cols[0]), :3], dtype=np.float32)

        fallback_digest = (
            (y0, y1, x0, x1),
            hash(alpha_crop.tobytes()),
            tuple(float(c) for c in rgb),
        )
        if active_entries is not None and fallback_digest in active_entries:
            hit = active_entries.pop(fallback_digest)
            active_entries[fallback_digest] = hit
            return hit

        blurred_alpha = gaussian_filter_fn(
            alpha_crop,
            sigma=sigma_pixels,
            mode="constant",
            cval=0.0,
        )
        np.clip(blurred_alpha, 0.0, 1.0, out=blurred_alpha)

        out = np.empty((y1 - y0, x1 - x0, 4), dtype=np.float32)
        out[..., 0] = rgb[0]
        out[..., 1] = rgb[1]
        out[..., 2] = rgb[2]
        out[..., 3] = blurred_alpha
        entry = (out, x0, h - y1)
        if active_entries is None:
            cache_state = (cache_key, {fallback_digest: entry})
        else:
            if len(active_entries) >= 2:
                active_entries.pop(next(iter(active_entries)))
            active_entries[fallback_digest] = entry
        return entry

    def _clear_cache() -> None:
        nonlocal cache_state
        cache_state = None

    setattr(_blur_filter, "_clear_cache", _clear_cache)
    return _blur_filter


def _apply_artist_filter(artist: Any, agg_filter: Any) -> None:
    if agg_filter is not None and hasattr(artist, "set_agg_filter"):
        artist.set_agg_filter(agg_filter)


def _hide_contour_artists(contour_set: Any) -> None:
    if hasattr(contour_set, "set_visible"):
        contour_set.set_visible(False)

    if not isinstance(contour_set, Collection):
        for collection in getattr(contour_set, "collections", ()):
            collection.set_visible(False)


def _iter_contour_layers(contour_set: Any):
    hatches = list(getattr(contour_set, "hatches", ()) or ())
    if hasattr(contour_set, "get_paths") and hasattr(contour_set, "get_facecolors"):
        paths = list(contour_set.get_paths())
        facecolors = list(contour_set.get_facecolors())
        for index, path in enumerate(paths):
            facecolor = facecolors[index % len(facecolors)] if facecolors else "none"
            hatch = hatches[index % len(hatches)] if hatches else None
            yield path, facecolor, hatch
        return

    for index, collection in enumerate(getattr(contour_set, "collections", ())):
        facecolors = collection.get_facecolors()
        facecolor = facecolors[0] if len(facecolors) else "none"
        hatch = hatches[index % len(hatches)] if hatches else collection.get_hatch()
        for path in collection.get_paths():
            yield path, facecolor, hatch


def _resolve_hatch_edge_color(contour_set: Any) -> Any:
    hatch_color = mpl.rcParams.get("hatch.color", "edge")
    if isinstance(hatch_color, str) and hatch_color.lower() == "edge":
        get_edgecolors = getattr(contour_set, "get_edgecolors", None)
        if callable(get_edgecolors):
            for candidate in get_edgecolors():
                rgba = mcolors.to_rgba(candidate)
                if rgba[3] > 0.0:
                    return rgba
        return mpl.rcParams.get("lines.color", "black")
    return hatch_color


def _compute_view_bounds(ax: Any, margin: float) -> tuple[float, float, float, float, float, float]:
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    x_low, x_high = (x_min, x_max) if x_min <= x_max else (x_max, x_min)
    y_low, y_high = (y_min, y_max) if y_min <= y_max else (y_max, y_min)
    margin_f = max(float(margin), 0.0)
    margin_x = min(margin_f, 0.25 * (x_high - x_low))
    margin_y = min(margin_f, 0.25 * (y_high - y_low))
    return x_low, x_high, y_low, y_high, margin_x, margin_y


def _path_touches_view_boundary(
    path: Any,
    ax: Any,
    margin: float = 0.1,
    transform: Any = None,
    *,
    view_bounds: tuple[float, float, float, float, float, float] | None = None,
) -> bool:
    """Check if a path touches or extends beyond the axes view limits.

    Parameters
    ----------
    path : matplotlib.path.Path
        The path to check.
    ax : matplotlib.axes.Axes
        The axes containing the view limits.
    margin : float, default: 0.1
        Margin in data coordinates. Paths within this margin of the boundary
        are considered to touch it.
    transform : matplotlib.transforms.Transform, optional
        Path-to-display transform. When non-linear (e.g., Cartopy GeoAxes),
        the path is projected into ``ax.transData`` coordinates before testing
        against the axes limits.
    view_bounds : tuple, optional
        Precomputed ``(x_low, x_high, y_low, y_high, margin_x, margin_y)``.

    Returns
    -------
    bool
        True if the path touches or extends beyond the view boundary.
    """
    vertices = path.vertices
    if len(vertices) == 0:
        return False

    if view_bounds is None:
        x_low, x_high, y_low, y_high, margin_x, margin_y = _compute_view_bounds(ax, margin)
    else:
        x_low, x_high, y_low, y_high, margin_x, margin_y = view_bounds

    if transform is not None and _uses_projected_paths(transform, ax):
        projected_path = transform.transform_path(path)
        proj_verts = np.asarray(projected_path.vertices, dtype=float)
        if len(proj_verts) == 0:
            return False
        finite = np.all(np.isfinite(proj_verts), axis=1)
        if not bool(np.any(finite)):
            return False
        data_verts = np.asarray(ax.transData.inverted().transform(proj_verts[finite]), dtype=float)
        finite_data = np.all(np.isfinite(data_verts), axis=1)
        if not bool(np.any(finite_data)):
            return False
        valid = data_verts[finite_data]
        xmin = float(np.min(valid[:, 0]))
        xmax = float(np.max(valid[:, 0]))
        ymin = float(np.min(valid[:, 1]))
        ymax = float(np.max(valid[:, 1]))
    else:
        extents = path.get_extents()
        xmin, ymin, xmax, ymax = (
            float(extents.xmin),
            float(extents.ymin),
            float(extents.xmax),
            float(extents.ymax),
        )
        if not (np.isfinite(xmin) and np.isfinite(xmax) and np.isfinite(ymin) and np.isfinite(ymax)):
            finite = np.all(np.isfinite(vertices), axis=1)
            if not bool(np.any(finite)):
                return False
            valid = vertices[finite]
            xmin = float(np.min(valid[:, 0]))
            xmax = float(np.max(valid[:, 0]))
            ymin = float(np.min(valid[:, 1]))
            ymax = float(np.max(valid[:, 1]))

    return bool(
        xmin <= x_low + margin_x
        or xmax >= x_high - margin_x
        or ymin <= y_low + margin_y
        or ymax >= y_high - margin_y
    )


def _add_layered_shadow_artists(
    contour_set: Any,
    ax: Any,
    offset: tuple[float, float],
    color: Any,
    alpha: float,
    blur: float,
    boundary_margin: float = 0.1,
) -> list[Any]:
    transform = contour_set.get_transform()
    base_zorder = contour_set.get_zorder()
    dx, dy = offset
    offset_transform = mtransforms.ScaledTranslation(
        dx / 72.0,
        dy / 72.0,
        ax.figure.dpi_scale_trans,
    )
    blur_f = float(blur)
    blur_enabled = bool(np.isfinite(blur_f) and blur_f > 0.0)
    ax_patch = getattr(ax, "patch", None)

    # Hoist loop-invariant view bounds, DPI-aware edge width, and hatch color
    view_bounds = _compute_view_bounds(ax, boundary_margin)
    fig_dpi = ax.figure.dpi if hasattr(ax, "figure") else 72.0
    default_edge_width = float(np.clip(72.0 / fig_dpi, 0.25, 1.0))
    hatch_edge_color: Any = None
    hatch_edge_resolved = False

    artists: list[Any] = []
    fill_alpha = contour_set.get_alpha()
    for index, (path, facecolor, hatch) in enumerate(_iter_contour_layers(contour_set)):
        layer_zorder = base_zorder + index * 0.02

        # Only add shadow for paths that don't touch the view boundary
        # to avoid artifacts from truncated contours
        if not _path_touches_view_boundary(
            path,
            ax,
            margin=boundary_margin,
            transform=transform,
            view_bounds=view_bounds,
        ):
            shadow_collection = PathCollection(
                [path],
                facecolors=color,
                edgecolors="none",
                alpha=alpha,
                transform=transform + offset_transform,
                zorder=layer_zorder,
            )
            shadow_collection.set_clip_on(True)
            if ax_patch is not None:
                shadow_collection.set_clip_path(ax_patch)
            if blur_enabled:
                layer_filter = _blur_filter_factory(blur_f, color=color, ax=ax)
                _apply_artist_filter(shadow_collection, layer_filter)
            setattr(shadow_collection, "_skyborn_shadow_role", "shadow")
            setattr(shadow_collection, "_skyborn_shadow_base_alpha", float(alpha))
            ax.add_collection(shadow_collection)
            artists.append(shadow_collection)

        # Use matching edge color to eliminate white gaps between adjacent layers
        # caused by antialiasing artifacts. Disable antialiasing on fills to
        # eliminate gaps, but keep edges smooth with matching color and width.
        if hatch:
            if not hatch_edge_resolved:
                hatch_edge_color = _resolve_hatch_edge_color(contour_set)
                hatch_edge_resolved = True
            edge_color = hatch_edge_color
            edge_width = 0.0
        else:
            edge_color = facecolor
            edge_width = default_edge_width

        fill_collection = PathCollection(
            [path],
            facecolors=[facecolor],
            edgecolors=[edge_color],
            linewidths=edge_width,
            hatch=hatch,
            alpha=fill_alpha,
            transform=transform,
            zorder=layer_zorder + 0.01,
            antialiaseds=False,  # Disable AA to eliminate white line gaps
        )
        setattr(fill_collection, "_skyborn_shadow_role", "fill")
        setattr(fill_collection, "_skyborn_shadow_layer_index", index)
        setattr(fill_collection, "_skyborn_shadow_hatched", bool(hatch))
        ax.add_collection(fill_collection)
        artists.append(fill_collection)

    _hide_contour_artists(contour_set)
    return artists


def _iter_contour_layer_facecolors(contour_set: Any) -> list[Any]:
    if hasattr(contour_set, "get_paths") and hasattr(contour_set, "get_facecolors"):
        paths = list(contour_set.get_paths())
        facecolors = list(contour_set.get_facecolors())
        if not facecolors:
            return ["none"] * len(paths)
        return [facecolors[index % len(facecolors)] for index in range(len(paths))]

    colors: list[Any] = []
    for collection in getattr(contour_set, "collections", ()):
        facecolors = collection.get_facecolors()
        facecolor = facecolors[0] if len(facecolors) else "none"
        for _ in collection.get_paths():
            colors.append(facecolor)
    return colors


def _sync_shadow_contourf_colors(contour_set: Any, shadow_artists: list[Any]) -> None:
    layer_facecolors = _iter_contour_layer_facecolors(contour_set)
    if not layer_facecolors:
        return
    for artist in shadow_artists:
        if getattr(artist, "_skyborn_shadow_role", None) != "fill":
            continue
        layer_index = getattr(artist, "_skyborn_shadow_layer_index", None)
        if layer_index is None or not (0 <= int(layer_index) < len(layer_facecolors)):
            continue
        facecolor = layer_facecolors[int(layer_index)]
        artist.set_facecolor([facecolor])
        if not getattr(artist, "_skyborn_shadow_hatched", False):
            artist.set_edgecolor([facecolor])


def _sync_arrow_contour_colors(contour_set: Any, arrow_artists: list[Any]) -> None:
    to_rgba = getattr(contour_set, "to_rgba", None)
    if not callable(to_rgba):
        return
    for artist in arrow_artists:
        level = getattr(artist, "_skyborn_contour_level", None)
        if level is None:
            continue
        rgba = to_rgba(level)
        if isinstance(artist, LineCollection):
            artist.set_colors([rgba])
        elif isinstance(artist, PolyCollection):
            artist.set_facecolor([rgba])
            artist.set_edgecolor([rgba])


_install_layered_remove_hook = _install_contour_proxy_hooks


def _initialize_contour_xy(
    z: ma.MaskedArray,
    origin: Any,
    extent: Any,
) -> tuple[np.ndarray, np.ndarray]:
    if z.ndim != 2:
        raise TypeError(f"Input z must be 2D, not {z.ndim}D")
    if z.shape[0] < 2 or z.shape[1] < 2:
        raise TypeError(f"Input z must be at least a (2, 2) shaped array, but has shape {z.shape}")

    ny, nx = z.shape
    if origin is None:
        if extent is None:
            return np.meshgrid(np.arange(nx), np.arange(ny))
        x0, x1, y0, y1 = extent
        return np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))

    if extent is None:
        x0, x1, y0, y1 = (0, nx, 0, ny)
    else:
        x0, x1, y0, y1 = extent

    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    x = x0 + (np.arange(nx) + 0.5) * dx
    y = y0 + (np.arange(ny) + 0.5) * dy
    if origin == "upper":
        y = y[::-1]
    return np.meshgrid(x, y)


def _read_z_contourpy_call(
    ax: Any,
    args: list[Any],
    kwargs: dict[str, Any],
) -> _ContourpyCall:
    del ax
    z = ma.asarray(args[0])
    x, y = _initialize_contour_xy(z, kwargs.get("origin"), kwargs.get("extent"))
    return _ContourpyCall(x=x, y=y, z=z)


def _read_z_levels_contourpy_call(
    ax: Any,
    args: list[Any],
    kwargs: dict[str, Any],
) -> _ContourpyCall:
    call = _read_z_contourpy_call(ax, args, kwargs)
    return _ContourpyCall(x=call.x, y=call.y, z=call.z, levels_arg=args[1])


def _check_contour_xyz(
    ax: Any,
    x: Any,
    y: Any,
    z: Any,
    kwargs: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, ma.MaskedArray]:
    x, y = ax._process_unit_info([("x", x), ("y", y)], kwargs)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = ma.asarray(z)

    if z.ndim != 2:
        raise TypeError(f"Input z must be 2D, not {z.ndim}D")
    if z.shape[0] < 2 or z.shape[1] < 2:
        raise TypeError(f"Input z must be at least a (2, 2) shaped array, but has shape {z.shape}")

    ny, nx = z.shape
    if x.ndim != y.ndim:
        raise TypeError(f"Number of dimensions of x ({x.ndim}) and y ({y.ndim}) do not match")
    if x.ndim == 1:
        if x.shape[0] != nx:
            raise TypeError(f"Length of x ({x.shape[0]}) must match number of columns in z ({nx})")
        if y.shape[0] != ny:
            raise TypeError(f"Length of y ({y.shape[0]}) must match number of rows in z ({ny})")
        x, y = np.meshgrid(x, y)
    elif x.ndim == 2:
        if x.shape != z.shape:
            raise TypeError(f"Shapes of x {x.shape} and z {z.shape} do not match")
        if y.shape != z.shape:
            raise TypeError(f"Shapes of y {y.shape} and z {z.shape} do not match")
    else:
        raise TypeError(f"Inputs x and y must be 1D or 2D, not {x.ndim}D")

    return x, y, z


def _read_xyz_contourpy_call(
    ax: Any,
    args: list[Any],
    kwargs: dict[str, Any],
) -> _ContourpyCall:
    x, y, z = _check_contour_xyz(ax, args[0], args[1], args[2], kwargs)
    return _ContourpyCall(x=x, y=y, z=z)


def _read_xyz_levels_contourpy_call(
    ax: Any,
    args: list[Any],
    kwargs: dict[str, Any],
) -> _ContourpyCall:
    call = _read_xyz_contourpy_call(ax, args, kwargs)
    return _ContourpyCall(x=call.x, y=call.y, z=call.z, levels_arg=args[3])


_CONTOURPY_CALL_READERS = {
    1: _read_z_contourpy_call,
    2: _read_z_levels_contourpy_call,
    3: _read_xyz_contourpy_call,
    4: _read_xyz_levels_contourpy_call,
}


def _auto_contour_levels(
    zmin: float,
    zmax: float,
    levels: int,
) -> np.ndarray:
    locator = mpl.ticker.MaxNLocator(levels + 1, min_n_ticks=1)
    values = np.asarray(locator.tick_values(zmin, zmax), dtype=np.float64)
    under = np.nonzero(values < zmin)[0]
    start = under[-1] if len(under) else 0
    over = np.nonzero(values > zmax)[0]
    stop = over[0] + 1 if len(over) else len(values)
    if stop - start < 3:
        start, stop = 0, len(values)
    return values[start:stop]


def _prepare_contourpy_z(
    z: ma.MaskedArray,
    norm: Any,
) -> tuple[ma.MaskedArray, bool]:
    z = ma.masked_invalid(z, copy=False)
    logscale = norm is not None and isinstance(norm, mpl.colors.LogNorm)
    if logscale:
        z = ma.masked_where(z <= 0, z)
    return z, logscale


def _resolve_contourpy_levels(
    z: ma.MaskedArray,
    levels_arg: Any,
    logscale: bool,
) -> np.ndarray | None:
    if levels_arg is not None and not isinstance(levels_arg, Integral):
        return np.asarray(levels_arg, dtype=np.float64)

    z_valid = ma.masked_invalid(z, copy=False)
    if ma.count(z_valid) == 0:
        return None

    zmin = float(z_valid.min())
    zmax = float(z_valid.max())

    if levels_arg is None:
        if np.issubdtype(z.dtype, bool):
            return np.asarray([0.0, 0.5, 1.0], dtype=np.float64)
        return None if logscale else _auto_contour_levels(zmin, zmax, 7)

    return None if logscale else _auto_contour_levels(zmin, zmax, int(levels_arg))


def _validate_contourpy_levels(levels: np.ndarray) -> None:
    if len(levels) < 2:
        raise ValueError("Filled contours require at least 2 levels.")
    if not bool(np.all(np.isfinite(levels))):
        raise ValueError("Contour levels must be finite")
    if len(levels) > 1 and np.min(np.diff(levels)) <= 0.0:
        raise ValueError("Contour levels must be increasing")


def _resolve_contourpy_input(
    ax: Any,
    args: list[Any],
    kwargs: dict[str, Any],
) -> _ContourpyInput | None:
    reader = _CONTOURPY_CALL_READERS.get(len(args))
    if reader is None:
        return None

    call = reader(ax, args, kwargs)
    keyword_levels = kwargs.get("levels", None)
    if call.levels_arg is not None and keyword_levels is not None:
        return None

    z, logscale = _prepare_contourpy_z(call.z, kwargs.get("norm"))
    levels_arg = keyword_levels if keyword_levels is not None else call.levels_arg
    levels = _resolve_contourpy_levels(z, levels_arg, logscale)
    if levels is None:
        return None

    _validate_contourpy_levels(levels)
    return _ContourpyInput(x=call.x, y=call.y, z=z, levels=levels)


def _contourpy_supported(kwargs: dict[str, Any]) -> bool:
    return bool(
        not _CONTOURPY_FALLBACK_KWARGS.intersection(kwargs) and kwargs.get("extend", "neither") == "neither"
    )


def _contourpy_generator_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    algorithm = kwargs.get("algorithm", mpl.rcParams["contour.algorithm"])
    mpl.rcParams.validate["contour.algorithm"](algorithm)
    corner_mask = kwargs.get("corner_mask", None)
    if corner_mask is None:
        corner_mask = False if algorithm == "mpl2005" else mpl.rcParams["contour.corner_mask"]

    generator_kwargs = {
        "name": algorithm,
        "corner_mask": corner_mask,
        "fill_type": FillType.OuterCode,
    }
    nchunk = int(kwargs.get("nchunk", 0) or 0)
    if nchunk > 0:
        generator_kwargs["chunk_size"] = nchunk
    return generator_kwargs


def _precomputed_contour_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    contour_kwargs = dict(kwargs)
    for key in ("levels", "algorithm", "corner_mask", "nchunk"):
        contour_kwargs.pop(key, None)
    return contour_kwargs


def _contourpy_contourf(
    ax: Any,
    args: list[Any],
    kwargs: dict[str, Any],
) -> QuadContourSet | None:
    if (
        not _contourpy_supported(kwargs)
        or hasattr(ax, "projection")
        or hasattr(kwargs.get("transform"), "_as_mpl_transform")
    ):
        return None

    contour_input = _resolve_contourpy_input(ax, args, kwargs)
    if contour_input is None:
        return None

    contour_generator = contourpy.contour_generator(
        contour_input.x,
        contour_input.y,
        contour_input.z,
        **_contourpy_generator_kwargs(kwargs),
    )
    allsegs = []
    allkinds = []
    for lower, upper in zip(contour_input.levels[:-1], contour_input.levels[1:]):
        filled_result = contour_generator.filled(float(lower), float(upper))
        segs, kinds = filled_result[0], filled_result[1]
        allsegs.append(segs)
        allkinds.append(kinds)
    if not any(segs for segs in allsegs):
        return None

    return _PrecomputedQuadContourSet(
        ax,
        contour_input.levels,
        allsegs,
        allkinds,
        filled=True,
        **_precomputed_contour_kwargs(kwargs),
    )


def _to_float64_coords(raw: Any, converter: Any) -> np.ndarray | None:
    """Convert coordinate input to float64, falling back to axes unit conversion."""
    try:
        return np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        try:
            return np.asarray(converter(raw), dtype=np.float64)
        except (TypeError, ValueError, ArithmeticError, RuntimeError):
            return None


def _sign_1d_monotonic(arr: np.ndarray) -> float:
    """Return +1.0 (increasing), -1.0 (decreasing), or 0.0 (degenerate 1D coords)."""
    d = float(arr[-1] - arr[0])
    if np.isfinite(d) and d != 0.0:
        return 1.0 if d > 0.0 else -1.0

    finite = arr[np.isfinite(arr)]
    if finite.size < 2:
        return 0.0

    d_fin = float(finite[-1] - finite[0])
    if np.isfinite(d_fin) and d_fin != 0.0:
        return 1.0 if d_fin > 0.0 else -1.0

    med = float(np.nanmedian(np.diff(finite)))
    if med > 0.0:
        return 1.0
    if med < 0.0:
        return -1.0
    return 0.0


def _infer_contour_grid_orientation_sign(
    ax: Any,
    args: list[Any],
    kwargs: dict[str, Any],
) -> float:
    """Infer data-space handedness (+1.0, -1.0, or 0.0) of the contour input grid."""
    data = kwargs.get("data")
    resolved_args = list(args)
    if data is not None:
        resolved_args = [data[a] if isinstance(a, str) and a in data else a for a in resolved_args]

    nargs = len(resolved_args)
    if nargs in (1, 2):
        sign = 1.0
        origin = kwargs.get("origin")
        if origin == "image":
            origin = mpl.rcParams.get("image.origin", "upper")
        if origin == "upper":
            sign = -sign

        extent = kwargs.get("extent")
        if extent is not None:
            try:
                x0, x1, y0, y1 = (float(v) for v in extent)
            except (TypeError, ValueError):
                return 0.0
            if np.isfinite(x0) and np.isfinite(x1) and np.isfinite(y0) and np.isfinite(y1):
                dx = x1 - x0
                dy = y1 - y0
                if dx == 0.0 or dy == 0.0:
                    return 0.0
                if dx * dy < 0.0:
                    sign = -sign
            else:
                return 0.0
        return sign

    if nargs not in (3, 4):
        return 0.0

    x = _to_float64_coords(resolved_args[0], ax.convert_xunits)
    y = _to_float64_coords(resolved_args[1], ax.convert_yunits)
    if x is None or y is None:
        return 0.0

    if x.ndim == 1 and y.ndim == 1:
        if x.size < 2 or y.size < 2:
            return 0.0
        sx = _sign_1d_monotonic(x)
        sy = _sign_1d_monotonic(y)
        if sx == 0.0 or sy == 0.0:
            return 0.0
        return sx * sy

    if x.ndim == 2 and y.ndim == 2 and x.shape == y.shape:
        ny, nx = x.shape
        if ny < 2 or nx < 2:
            return 0.0

        rows = np.linspace(0, ny - 2, min(8, ny - 1), dtype=np.intp)
        cols = np.linspace(0, nx - 2, min(8, nx - 1), dtype=np.intp)
        r = rows[:, None]
        c = cols[None, :]
        dx_j = x[r, c + 1] - x[r, c]
        dy_j = y[r, c + 1] - y[r, c]
        dx_i = x[r + 1, c] - x[r, c]
        dy_i = y[r + 1, c] - y[r, c]
        det = dx_j * dy_i - dy_j * dx_i
        finite = det[np.isfinite(det) & (det != 0.0)]
        if finite.size > 0:
            pos = int(np.count_nonzero(finite > 0.0))
            neg = int(finite.size - pos)
            if pos != neg:
                return 1.0 if pos > neg else -1.0
            return 0.0

        dx_j_all = x[:-1, 1:] - x[:-1, :-1]
        dy_j_all = y[:-1, 1:] - y[:-1, :-1]
        dx_i_all = x[1:, :-1] - x[:-1, :-1]
        dy_i_all = y[1:, :-1] - y[:-1, :-1]
        det_all = dx_j_all * dy_i_all - dy_j_all * dx_i_all
        finite_all = det_all[np.isfinite(det_all) & (det_all != 0.0)]
        if finite_all.size > 0:
            pos_all = int(np.count_nonzero(finite_all > 0.0))
            neg_all = int(finite_all.size - pos_all)
            if pos_all != neg_all:
                return 1.0 if pos_all > neg_all else -1.0
        return 0.0

    return 0.0


def _normalize_contour_dataarray_args(
    remaining_args: list[Any],
    *,
    role: str = "data",
) -> list[Any]:
    """Expand ``[da]`` or ``[da, levels]`` DataArray shorthand to ``[x, y, aligned_da, *tail]``."""
    if len(remaining_args) in (1, 2) and _is_xarray_dataarray(remaining_args[0]):
        x_coord, y_coord, aligned_da, _, _ = _resolve_dataarray_2d_coords(
            remaining_args[0],
            role=role,
        )
        return [x_coord, y_coord, aligned_da, *remaining_args[1:]]
    return remaining_args


def _validate_cyclic_mode(value: Any) -> bool | Literal["auto"]:
    """Validate *cyclic* as ``True``, ``False``, or ``'auto'``."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value == "auto":
        return "auto"
    raise ValueError(f"cyclic must be True, False, or 'auto', got {value!r}")


def _warn_if_missing_contour_geoaxes_transform(
    ax: Any,
    remaining_args: list[Any],
    kwargs: dict[str, Any],
    *,
    func_name: str,
    stacklevel: int = 4,
) -> None:
    """Warn when degree-like contour coordinates omit ``transform`` on a projected GeoAxes."""
    if kwargs.get("transform") is not None or len(remaining_args) not in (3, 4):
        return
    data = kwargs.get("data")
    x_arg, y_arg = remaining_args[0], remaining_args[1]
    if data is not None:
        if isinstance(x_arg, str) and x_arg in data:
            x_arg = data[x_arg]
        if isinstance(y_arg, str) and y_arg in data:
            y_arg = data[y_arg]
    _warn_if_missing_geoaxes_transform(
        ax,
        x_arg,
        y_arg,
        None,
        func_name=func_name,
        stacklevel=stacklevel,
    )


def _apply_cyclic_contour_wrap(
    ax: Any,
    remaining_args: list[Any],
    kwargs: dict[str, Any],
    *,
    cyclic: bool | Literal["auto"],
    period_x: float | None,
) -> list[Any]:
    """Apply optional cyclic longitude wrapping to normalized contour positional arguments."""
    if cyclic is False or len(remaining_args) not in (3, 4):
        return remaining_args

    is_geographic = _is_geographic_transform(ax, kwargs.get("transform"))
    if cyclic == "auto" and not is_geographic:
        return remaining_args

    data = kwargs.get("data")
    x_arg, y_arg, z_arg = remaining_args[0], remaining_args[1], remaining_args[2]
    if data is not None:
        if isinstance(x_arg, str) and x_arg in data:
            x_arg = data[x_arg]
        if isinstance(y_arg, str) and y_arg in data:
            y_arg = data[y_arg]
        if isinstance(z_arg, str) and z_arg in data:
            z_arg = data[z_arg]

    x_out, y_out, z_out = _append_cyclic_rectilinear_grid(
        x_arg,
        y_arg,
        z_arg,
        cyclic=cyclic,
        period_x=period_x,
        is_geographic=is_geographic,
    )
    if x_out is x_arg and y_out is y_arg and z_out is z_arg:
        return remaining_args
    return [x_out, y_out, z_out, *remaining_args[3:]]


@overload
def arrow_contour(
    ax: Axes,
    data: xr.DataArray,
    levels: Any = ...,
    /,
    *,
    arrows: bool = True,
    arrow_count: int = 1,
    arrow_size: float = 0.45,
    arrow_length_fraction: float = 0.035,
    arrow_length_points: float | None = None,
    arrow_max_length: float = 10.0,
    positive_direction: Literal["clockwise", "counterclockwise"] = "clockwise",
    arrow_color: Any = None,
    arrow_linewidth: float | None = None,
    arrow_zorder: float | None = None,
    arrowstyle: Literal["swept", "line", "filled"] | None = None,
    arrow_style: Literal["swept", "line", "filled"] | None = None,
    arrow_angle: float = 22.5,
    arrow_min_spacing: float | None = None,
    arrow_min_path_length: float | None = None,
    cyclic: bool | Literal["auto"] = "auto",
    period_x: float | None = None,
    **kwargs: Any,
) -> QuadContourSet: ...


@overload
def arrow_contour(
    data: xr.DataArray,
    levels: Any = ...,
    /,
    *,
    ax: Axes | None = None,
    arrows: bool = True,
    arrow_count: int = 1,
    arrow_size: float = 0.45,
    arrow_length_fraction: float = 0.035,
    arrow_length_points: float | None = None,
    arrow_max_length: float = 10.0,
    positive_direction: Literal["clockwise", "counterclockwise"] = "clockwise",
    arrow_color: Any = None,
    arrow_linewidth: float | None = None,
    arrow_zorder: float | None = None,
    arrowstyle: Literal["swept", "line", "filled"] | None = None,
    arrow_style: Literal["swept", "line", "filled"] | None = None,
    arrow_angle: float = 22.5,
    arrow_min_spacing: float | None = None,
    arrow_min_path_length: float | None = None,
    cyclic: bool | Literal["auto"] = "auto",
    period_x: float | None = None,
    **kwargs: Any,
) -> QuadContourSet: ...


@overload
def arrow_contour(
    ax: Axes,
    *args: Any,
    arrows: bool = True,
    arrow_count: int = 1,
    arrow_size: float = 0.45,
    arrow_length_fraction: float = 0.035,
    arrow_length_points: float | None = None,
    arrow_max_length: float = 10.0,
    positive_direction: Literal["clockwise", "counterclockwise"] = "clockwise",
    arrow_color: Any = None,
    arrow_linewidth: float | None = None,
    arrow_zorder: float | None = None,
    arrowstyle: Literal["swept", "line", "filled"] | None = None,
    arrow_style: Literal["swept", "line", "filled"] | None = None,
    arrow_angle: float = 22.5,
    arrow_min_spacing: float | None = None,
    arrow_min_path_length: float | None = None,
    cyclic: bool | Literal["auto"] = "auto",
    period_x: float | None = None,
    **kwargs: Any,
) -> QuadContourSet: ...


@overload
def arrow_contour(
    *args: Any,
    ax: Axes | None = None,
    arrows: bool = True,
    arrow_count: int = 1,
    arrow_size: float = 0.45,
    arrow_length_fraction: float = 0.035,
    arrow_length_points: float | None = None,
    arrow_max_length: float = 10.0,
    positive_direction: Literal["clockwise", "counterclockwise"] = "clockwise",
    arrow_color: Any = None,
    arrow_linewidth: float | None = None,
    arrow_zorder: float | None = None,
    arrowstyle: Literal["swept", "line", "filled"] | None = None,
    arrow_style: Literal["swept", "line", "filled"] | None = None,
    arrow_angle: float = 22.5,
    arrow_min_spacing: float | None = None,
    arrow_min_path_length: float | None = None,
    cyclic: bool | Literal["auto"] = "auto",
    period_x: float | None = None,
    **kwargs: Any,
) -> QuadContourSet: ...


def arrow_contour(
    *args: Any,
    ax: Axes | None = None,
    arrows: bool = True,
    arrow_count: int = 1,
    arrow_size: float = 0.45,
    arrow_length_fraction: float = 0.035,
    arrow_length_points: float | None = None,
    arrow_max_length: float = 10.0,
    positive_direction: Literal["clockwise", "counterclockwise"] = "clockwise",
    arrow_color: Any = None,
    arrow_linewidth: float | None = None,
    arrow_zorder: float | None = None,
    arrowstyle: Literal["swept", "line", "filled"] | None = None,
    arrow_style: Literal["swept", "line", "filled"] | None = None,
    arrow_angle: float = 22.5,
    arrow_min_spacing: float | None = None,
    arrow_min_path_length: float | None = None,
    cyclic: bool | Literal["auto"] = "auto",
    period_x: float | None = None,
    **kwargs: Any,
) -> QuadContourSet:
    """Draw contour lines with directional arrowheads along each line.

    Ordinary positional and keyword arguments are forwarded to ``Axes.contour``.
    When a single 2D ``xarray.DataArray`` (optionally followed by ``levels``) is
    passed without explicit ``x`` and ``y`` arrays, 1D CF or 2D auxiliary
    curvilinear coordinates are automatically extracted and aligned to
    ``(y, x)`` order before contouring (e.g., ``arrow_contour(ax, da)`` or
    ``arrow_contour(ax, da, levels)``).
    Both closed contour paths and boundary-clipped open contour segments are
    oriented consistently with ``positive_direction`` in the current displayed
    axes coordinates before arrowheads are placed (closed contours orient
    positive levels clockwise and negative levels counterclockwise by default;
    open contours keep ``_skyborn_contour_direction = "forward"``).

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        Target axes. If omitted, ``matplotlib.pyplot.gca()`` is used. The axes
        may also be supplied as the first positional argument.
    arrows : bool, default: True
        Whether to add arrowheads.
    arrow_count : int, default: 1
        Number of arrowheads to place on each contour segment.
    arrow_size : float, default: 0.45
        Arrowhead width relative to the local arrowhead length.
    arrow_length_fraction : float, default: 0.035
        Fraction of the contour-segment length used for each arrow body.
        Mutually exclusive with ``arrow_length_points``.
    arrow_length_points : float, optional
        Absolute arrowhead length in points for cross-figure comparison. When
        specified, all arrows will have this exact length regardless of contour
        segment length, enabling consistent visual comparison across different
        plots. Takes priority over ``arrow_length_fraction`` if both are provided.
    arrow_max_length : float, default: 10.0
        Maximum arrowhead side length in points. Only used when
        ``arrow_length_fraction`` is active (ignored if ``arrow_length_points``
        is specified).
    positive_direction : {"clockwise", "counterclockwise"}, default: "clockwise"
        Direction used for positive contours (both closed loops and open
        segments). Negative contours use the opposite direction. Direction is
        evaluated in the current display coordinates, so set final axis limits
        or inverted pressure axes before calling ``arrow_contour``.
    arrow_color : color-like, optional
        Arrow color. Defaults to the matching contour line color.
    arrow_linewidth : float, optional
        Arrow line width. Defaults to the matching contour line width.
    arrow_zorder : float, optional
        Arrow z-order. Defaults to slightly above the contour line.
    arrowstyle : {"swept", "line", "filled"}, default: "swept"
        Arrow rendering style.
        "swept" uses NCL/NCAR Graphics-style swept-back barbs (see
        ``drwvec.f`` in NCAR Graphics, default style): both barbs originate
        at the arrow tip and sweep back at ``arrow_angle`` degrees from the
        reversed shaft direction, giving a narrow, sharp look.
        "line" uses a flat-backed V-shaped line segment (original style),
        with both barbs fanning out perpendicular to the shaft from its
        base.
        "filled" uses solid triangular arrowheads.
    arrow_style : {"swept", "line", "filled"}, optional
        Deprecated alias for ``arrowstyle``. Emits a ``DeprecationWarning``.
    arrow_angle : float, default: 22.5
        Sweep-back angle in degrees for each barb, measured from the
        reversed shaft direction. Only used when ``arrowstyle="swept"``.
        NCAR Graphics uses 22.5 degrees by default.
    arrow_min_spacing : float, optional
        Minimum spacing in display pixels between arrows, both within the same
        contour line and across nearby contour lines. When contour lines are
        densely packed (e.g., tight gradients), this prevents arrow crowding by
        skipping arrows that would be too close to existing ones. Similar to NCL's
        ``vcMinDistanceF``. If not specified, uses an automatic spacing based on
        arrow length (typically 2.5× arrow length).
    arrow_min_path_length : float, optional
        Minimum contour path length in display points required to draw an
        arrowhead. The contour line itself is always drawn regardless of this
        setting. When ``None`` (default), arrowheads are automatically skipped
        on paths shorter than ``6.0 * local_arrow_length`` while keeping the
        contour line visible. Set to ``0.0`` to disable length-based skipping.
    cyclic : bool or {"auto"}, default: "auto"
        Whether to append a periodic longitude/x endpoint column before
        contouring. When ``"auto"``, wraps automatically only when the effective
        coordinate transform is geographic (e.g., a geographic Cartopy ``GeoAxes``
        or ``transform=ccrs.PlateCarree()``) and the x-coordinate spans a full
        360-degree longitude domain without an existing cyclic endpoint. On
        projected Cartopy ``GeoAxes``, pass ``transform=ccrs.PlateCarree()`` for
        lon/lat degree grids. ``True`` wraps any open 1D or rectilinear 2D grid;
        ``False`` disables wrapping.
    period_x : float, optional
        Positive periodic domain length along the x-axis used when closing a
        cyclic seam. When omitted, defaults to ``360.0`` under ``cyclic="auto"``
        or is inferred automatically under ``cyclic=True``.

    Returns
    -------
    matplotlib.contour.QuadContourSet
        The contour set returned by ``Axes.contour``. Added arrow artists are
        available as ``result._skyborn_arrow_contour_artists``.
    """
    arrows_enabled = bool(arrows)
    arrow_count = _validate_positive_int(arrow_count, "arrow_count")
    arrow_size = _validate_positive_float(arrow_size, "arrow_size")
    arrow_length_fraction = _validate_positive_float(
        arrow_length_fraction,
        "arrow_length_fraction",
    )
    if arrow_length_points is not None:
        arrow_length_points = _validate_positive_float(arrow_length_points, "arrow_length_points")
    arrow_max_length = _validate_positive_float(
        arrow_max_length,
        "arrow_max_length",
    )
    resolved_direction = _validate_contour_direction(
        positive_direction,
        "positive_direction",
    )
    if arrowstyle is not None and arrow_style is not None:
        raise TypeError("arrow_contour() received both arrowstyle and arrow_style")
    if arrow_style is not None:
        warnings.warn(
            "arrow_style is deprecated, use arrowstyle instead",
            DeprecationWarning,
            stacklevel=2,
        )
        style_param_name = "arrow_style"
        resolved_arrow_style: Any = arrow_style
    else:
        style_param_name = "arrowstyle"
        resolved_arrow_style = "swept" if arrowstyle is None else arrowstyle
    if resolved_arrow_style not in {"filled", "line", "swept"}:
        raise ValueError(f"{style_param_name} must be 'line', 'swept', or 'filled'")
    arrow_angle = _validate_positive_float(arrow_angle, "arrow_angle")
    if arrow_min_spacing is not None:
        arrow_min_spacing = _validate_positive_float(arrow_min_spacing, "arrow_min_spacing")
    if arrow_min_path_length is not None:
        arrow_min_path_length = _validate_non_negative_float(arrow_min_path_length, "arrow_min_path_length")
    resolved_cyclic = _validate_cyclic_mode(cyclic)
    resolved_period_x = None if period_x is None else _validate_positive_float(period_x, "period_x")

    remaining_args = list(args)
    if remaining_args and _looks_like_axes(remaining_args[0]):
        if ax is not None:
            raise TypeError("arrow_contour() received Axes both positionally and via ax=")
        ax = remaining_args.pop(0)

    if ax is None:
        ax = plt.gca()

    remaining_args = _normalize_contour_dataarray_args(remaining_args)
    _warn_if_missing_contour_geoaxes_transform(
        ax,
        remaining_args,
        kwargs,
        func_name="arrow_contour",
        stacklevel=4,
    )
    remaining_args = _apply_cyclic_contour_wrap(
        ax,
        remaining_args,
        kwargs,
        cyclic=resolved_cyclic,
        period_x=resolved_period_x,
    )
    contour_set = ax.contour(*remaining_args, **kwargs)
    arrow_artists: list[Any] = []
    if arrows_enabled:
        grid_orientation_sign = _infer_contour_grid_orientation_sign(ax, remaining_args, kwargs)
        arrow_artists = _add_contour_arrows(
            contour_set,
            ax,
            arrow_count=arrow_count,
            arrow_size=arrow_size,
            arrow_length_fraction=arrow_length_fraction,
            arrow_length_points=arrow_length_points,
            arrow_max_length=arrow_max_length,
            positive_direction=resolved_direction,
            arrow_color=arrow_color,
            arrow_linewidth=arrow_linewidth,
            zorder=arrow_zorder,
            arrow_style=resolved_arrow_style,
            arrow_angle=arrow_angle,
            arrow_min_spacing=arrow_min_spacing,
            arrow_min_path_length=arrow_min_path_length,
            grid_orientation_sign=grid_orientation_sign,
        )
        _hide_contour_artists(contour_set)
        has_fixed_color = arrow_color is not None or kwargs.get("colors") is not None
        arrow_base_zorder = contour_set.get_zorder() if arrow_zorder is None else arrow_zorder
        _install_contour_proxy_hooks(
            contour_set,
            arrow_artists,
            base_zorder=arrow_base_zorder,
            on_color_change=(
                None if has_fixed_color else lambda cs: _sync_arrow_contour_colors(cs, arrow_artists)
            ),
        )

    setattr(contour_set, "_skyborn_arrow_contour_artists", arrow_artists)
    setattr(contour_set, "_skyborn_contour_arrows", arrow_artists)
    return contour_set


@overload
def arrow_contour_clabel(
    contour_set: QuadContourSet,
    *,
    fontsize: str | float | None = None,
    inline: bool = True,
    inline_spacing: float = 5,
    fmt: Any = None,
    colors: Any = None,
    use_clabeltext: bool = False,
    manual: Any = None,
    rightside_up: bool = True,
    zorder: float | None = None,
    **kwargs: Any,
) -> list[Text]: ...


@overload
def arrow_contour_clabel(
    contour_set: QuadContourSet,
    levels: Any,
    *,
    fontsize: str | float | None = None,
    inline: bool = True,
    inline_spacing: float = 5,
    fmt: Any = None,
    colors: Any = None,
    use_clabeltext: bool = False,
    manual: Any = None,
    rightside_up: bool = True,
    zorder: float | None = None,
    **kwargs: Any,
) -> list[Text]: ...


def arrow_contour_clabel(
    contour_set: QuadContourSet,
    *args: Any,
    fontsize: str | float | None = None,
    inline: bool = True,
    inline_spacing: float = 5,
    fmt: Any = None,
    colors: Any = None,
    use_clabeltext: bool = False,
    manual: Any = None,
    rightside_up: bool = True,
    zorder: float | None = None,
    **kwargs: Any,
) -> list[Text]:
    """Label ``arrow_contour`` lines, placing labels clear of the arrowheads.

    This is a thin wrapper around ``Axes.clabel``. For each contour line
    produced by :func:`arrow_contour`, it picks a label anchor point (by arc
    length along the line) that is as far as possible from that line's
    arrowheads, then passes those anchors to ``clabel`` via ``manual=``. This
    mirrors NCL's behavior of routing contour labels around vector/arrow
    glyphs so labels and arrowheads do not overlap.

    Parameters
    ----------
    contour_set : matplotlib.contour.QuadContourSet
        The contour set returned by :func:`arrow_contour`.
    *args, **kwargs :
        Forwarded to ``Axes.clabel``. If ``manual`` is already supplied, it is
        used as-is and no automatic label placement is performed.

    Returns
    -------
    list of matplotlib.text.Text
        The label text artists returned by ``Axes.clabel``.
    """
    clabel_kwargs: dict[str, Any] = dict(kwargs)
    clabel_kwargs["inline"] = inline
    clabel_kwargs["inline_spacing"] = inline_spacing
    clabel_kwargs["use_clabeltext"] = use_clabeltext
    clabel_kwargs["rightside_up"] = rightside_up
    if fontsize is not None:
        clabel_kwargs["fontsize"] = fontsize
    if fmt is not None:
        clabel_kwargs["fmt"] = fmt
    if colors is not None:
        clabel_kwargs["colors"] = colors
    if zorder is not None:
        clabel_kwargs["zorder"] = zorder
    if manual is not None:
        clabel_kwargs["manual"] = manual
    else:
        label_positions = _arrow_contour_label_positions(contour_set)
        if label_positions:
            clabel_kwargs["manual"] = label_positions
    return contour_set.axes.clabel(contour_set, *args, **clabel_kwargs)


@overload
def shadow_contourf(
    ax: Axes,
    data: xr.DataArray,
    levels: Any = ...,
    /,
    *,
    shadow: bool = True,
    shadow_offset: tuple[float, float] = (2.0, -2.0),
    shadow_alpha: float = 0.35,
    shadow_color: Any = "black",
    shadow_blur: float = 1.2,
    shadow_boundary_margin: float = 0.1,
    shadow_backend: Literal["standard", "fast", "auto"] | None = None,
    shadow_engine: Literal["standard", "fast", "auto"] | None = None,
    cyclic: bool | Literal["auto"] = "auto",
    period_x: float | None = None,
    **kwargs: Any,
) -> QuadContourSet: ...


@overload
def shadow_contourf(
    data: xr.DataArray,
    levels: Any = ...,
    /,
    *,
    ax: Axes | None = None,
    shadow: bool = True,
    shadow_offset: tuple[float, float] = (2.0, -2.0),
    shadow_alpha: float = 0.35,
    shadow_color: Any = "black",
    shadow_blur: float = 1.2,
    shadow_boundary_margin: float = 0.1,
    shadow_backend: Literal["standard", "fast", "auto"] | None = None,
    shadow_engine: Literal["standard", "fast", "auto"] | None = None,
    cyclic: bool | Literal["auto"] = "auto",
    period_x: float | None = None,
    **kwargs: Any,
) -> QuadContourSet: ...


@overload
def shadow_contourf(
    ax: Axes,
    *args: Any,
    shadow: bool = True,
    shadow_offset: tuple[float, float] = (2.0, -2.0),
    shadow_alpha: float = 0.35,
    shadow_color: Any = "black",
    shadow_blur: float = 1.2,
    shadow_boundary_margin: float = 0.1,
    shadow_backend: Literal["standard", "fast", "auto"] | None = None,
    shadow_engine: Literal["standard", "fast", "auto"] | None = None,
    cyclic: bool | Literal["auto"] = "auto",
    period_x: float | None = None,
    **kwargs: Any,
) -> QuadContourSet: ...


@overload
def shadow_contourf(
    *args: Any,
    ax: Axes | None = None,
    shadow: bool = True,
    shadow_offset: tuple[float, float] = (2.0, -2.0),
    shadow_alpha: float = 0.35,
    shadow_color: Any = "black",
    shadow_blur: float = 1.2,
    shadow_boundary_margin: float = 0.1,
    shadow_backend: Literal["standard", "fast", "auto"] | None = None,
    shadow_engine: Literal["standard", "fast", "auto"] | None = None,
    cyclic: bool | Literal["auto"] = "auto",
    period_x: float | None = None,
    **kwargs: Any,
) -> QuadContourSet: ...


def shadow_contourf(
    *args: Any,
    ax: Axes | None = None,
    shadow: bool = True,
    shadow_offset: tuple[float, float] = (2.0, -2.0),
    shadow_alpha: float = 0.35,
    shadow_color: Any = "black",
    shadow_blur: float = 1.2,
    shadow_boundary_margin: float = 0.1,
    shadow_backend: Literal["standard", "fast", "auto"] | None = None,
    shadow_engine: Literal["standard", "fast", "auto"] | None = None,
    cyclic: bool | Literal["auto"] = "auto",
    period_x: float | None = None,
    **kwargs: Any,
) -> QuadContourSet:
    """Draw a filled contour plot with an efficient drop-shadow effect.

    The positional and ordinary keyword arguments are forwarded to
    ``Axes.contourf``. When a single 2D ``xarray.DataArray`` (optionally
    followed by ``levels``) is passed without explicit ``x`` and ``y`` arrays,
    1D CF or 2D auxiliary curvilinear coordinates are automatically extracted
    and aligned to ``(y, x)`` order across all ``shadow_backend`` modes
    (e.g., ``shadow_contourf(ax, da)`` or ``shadow_contourf(ax, da, levels)``).
    The returned object is the main Matplotlib contour set,
    so it can still be passed to ``colorbar`` or adjusted like a normal
    ``contourf`` result.

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        Target axes. If omitted, ``matplotlib.pyplot.gca()`` is used. The axes
        may also be supplied as the first positional argument.
    shadow : bool, default: True
        Whether to draw the shadow.
    shadow_offset : tuple of float, default: (2.0, -2.0)
        Shadow offset in points. Positive x moves right and positive y moves up.
    shadow_alpha : float, default: 0.35
        Shadow opacity.
    shadow_color : color-like, default: "black"
        Shadow color.
    shadow_blur : float, default: 1.2
        Blur radius in points. Use ``0`` for a sharper and faster stepped shadow.
    shadow_boundary_margin : float, default: 0.1
        Margin in data coordinates for detecting paths near axes boundaries.
        Shadows are not drawn for contours within this distance of the view
        boundary to avoid artifacts from truncated paths.
    shadow_backend : {"standard", "fast", "auto"}, default: "standard"
        Geometry backend used for the main filled contour. ``"standard"`` follows
        Matplotlib's ordinary ``Axes.contourf`` path. ``"fast"`` precomputes
        supported filled-contour geometry before building the visible layers.
        ``"auto"`` uses the fast path when supported and otherwise falls back to
        the standard path.
    shadow_engine : {"standard", "fast", "auto"}, optional
        Deprecated alias for ``shadow_backend``. Emits a ``DeprecationWarning``.
    cyclic : bool or {"auto"}, default: "auto"
        Whether to append a periodic longitude/x endpoint column before
        contouring. When ``"auto"``, wraps automatically only when the effective
        coordinate transform is geographic (e.g., a geographic Cartopy ``GeoAxes``
        or ``transform=ccrs.PlateCarree()``) and the x-coordinate spans a full
        360-degree longitude domain without an existing cyclic endpoint. On
        projected Cartopy ``GeoAxes``, pass ``transform=ccrs.PlateCarree()`` for
        lon/lat degree grids. ``True`` wraps any open 1D or rectilinear 2D grid;
        ``False`` disables wrapping.
    period_x : float, optional
        Positive periodic domain length along the x-axis used when closing a
        cyclic seam. When omitted, defaults to ``360.0`` under ``cyclic="auto"``
        or is inferred automatically under ``cyclic=True``.

    Returns
    -------
    matplotlib.contour.QuadContourSet
        The main filled contour set.
    """
    shadow_enabled = bool(shadow)
    resolved_shadow_offset = _validate_shadow_offset(shadow_offset)
    resolved_shadow_alpha = float(shadow_alpha)
    resolved_shadow_blur = float(shadow_blur)
    resolved_shadow_boundary_margin = float(shadow_boundary_margin)
    if shadow_backend is not None and shadow_engine is not None:
        raise TypeError("shadow_contourf() received both shadow_backend and shadow_engine")
    if shadow_engine is not None:
        warnings.warn(
            "shadow_engine is deprecated, use shadow_backend instead",
            DeprecationWarning,
            stacklevel=2,
        )
        shadow_backend_name = "shadow_engine"
        raw_shadow_backend: Any = shadow_engine
    else:
        shadow_backend_name = "shadow_backend"
        raw_shadow_backend = "standard" if shadow_backend is None else shadow_backend
    resolved_shadow_backend = _normalize_shadow_backend(
        raw_shadow_backend,
        shadow_backend_name,
    )
    resolved_cyclic = _validate_cyclic_mode(cyclic)
    resolved_period_x = None if period_x is None else _validate_positive_float(period_x, "period_x")

    remaining_args = list(args)
    if remaining_args and _looks_like_axes(remaining_args[0]):
        if ax is not None:
            raise TypeError("shadow_contourf() received Axes both positionally and via ax=")
        ax = remaining_args.pop(0)

    if ax is None:
        ax = plt.gca()

    remaining_args = _normalize_contour_dataarray_args(remaining_args)
    _warn_if_missing_contour_geoaxes_transform(
        ax,
        remaining_args,
        kwargs,
        func_name="shadow_contourf",
        stacklevel=4,
    )
    remaining_args = _apply_cyclic_contour_wrap(
        ax,
        remaining_args,
        kwargs,
        cyclic=resolved_cyclic,
        period_x=resolved_period_x,
    )
    contour_kwargs = dict(kwargs)
    contour_set = None
    if resolved_shadow_backend in {"fast", "auto"}:
        contour_set = _contourpy_contourf(ax, remaining_args, contour_kwargs)

    if contour_set is None:
        contour_set = ax.contourf(*remaining_args, **contour_kwargs)

    shadow_artists: list[Any] = []
    if shadow_enabled:
        shadow_artists = _add_layered_shadow_artists(
            contour_set,
            ax,
            resolved_shadow_offset,
            shadow_color,
            resolved_shadow_alpha,
            resolved_shadow_blur,
            resolved_shadow_boundary_margin,
        )
        shadow_alpha_scales = {
            id(artist): float(getattr(artist, "_skyborn_shadow_base_alpha"))
            for artist in shadow_artists
            if getattr(artist, "_skyborn_shadow_role", None) == "shadow"
        }
        _install_contour_proxy_hooks(
            contour_set,
            shadow_artists,
            base_zorder=contour_set.get_zorder(),
            alpha_scales=shadow_alpha_scales,
            on_color_change=lambda cs: _sync_shadow_contourf_colors(cs, shadow_artists),
        )

    setattr(contour_set, "_skyborn_shadow_artists", shadow_artists)
    setattr(
        contour_set,
        "_skyborn_shadow_backend",
        "fast" if isinstance(contour_set, _PrecomputedQuadContourSet) else "standard",
    )
    setattr(
        contour_set,
        "_skyborn_shadow_engine",
        ("contourpy" if isinstance(contour_set, _PrecomputedQuadContourSet) else "matplotlib"),
    )
    return contour_set
