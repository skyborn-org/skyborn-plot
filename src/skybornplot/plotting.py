from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload
import warnings

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from ._core.result import _PlotSetBase
from ._shared.axes import _looks_like_axes
from ._shared.style import _finite_float
from ._split_axes import SplitVerticalAxes, split_vertical_axes

__all__ = [
    "GradientFillBetween",
    "SplitVerticalAxes",
    "split_vertical_axes",
    "add_equal_axes",
    "add_centered_axes",
    "createFigure",
    "create_figure",
    "gradient_fill_between",
]


@dataclass(repr=False)
class GradientFillBetween(_PlotSetBase):
    """Artists created by :func:`gradient_fill_between`."""

    images: list[AxesImage]
    clip_paths: list[PathPatch]
    legend_handle: PathPatch | None = None

    @property
    def axes(self) -> Axes | None:
        """Return the host axes from the managed gradient images."""
        for image in self.images:
            ax = getattr(image, "axes", None)
            if ax is not None:
                return ax
        if self.legend_handle is not None:
            return getattr(self.legend_handle, "axes", None)
        return None

    def _iter_artists(self) -> Iterable[Any]:
        return tuple(self.images)

    def _iter_removable_artists(self) -> Iterable[Any]:
        yield from self.images
        yield from self.clip_paths
        if self.legend_handle is not None:
            yield self.legend_handle

    def set_alpha(self, alpha: float | None) -> None:
        """Set opacity for all managed gradient images and any proxy legend handle."""
        super().set_alpha(alpha)
        if self.legend_handle is not None and hasattr(self.legend_handle, "set_alpha"):
            self.legend_handle.set_alpha(alpha)

    def set_clip_path(self, path: Any, transform: Any = None) -> None:
        """Apply an external clip path to each gradient image, or restore the fill-between patches on ``None``."""
        if path is None:
            for idx, image in enumerate(self.images):
                if image is None or not hasattr(image, "set_clip_path"):
                    continue
                if idx < len(self.clip_paths) and self.clip_paths[idx] is not None:
                    image.set_clip_path(self.clip_paths[idx])
                else:
                    image.set_clip_path(None)
            return
        super().set_clip_path(path, transform)

    def _repr_spec(self) -> tuple[str, list[str], list[tuple[str, Any]]]:
        from ._repr import cmap_name

        badges = [f"images={len(self.images)}", f"clip_paths={len(self.clip_paths)}"]
        fields: list[tuple[str, Any]] = [
            ("images", len(self.images)),
            ("clip_paths", len(self.clip_paths)),
        ]
        if self.images:
            first = self.images[0]
            cm = cmap_name(getattr(first, "cmap", None))
            if cm is not None:
                fields.append(("cmap", cm))
            alpha = first.get_alpha() if hasattr(first, "get_alpha") else None
            if alpha is not None:
                fields.append(("alpha", alpha))
        return "skybornplot.GradientFillBetween", badges, fields


def _resolve_axes_position(item: Axes, renderer: Any = None) -> mtransforms.Bbox:
    """Resolve *item*'s rendered position after locator and aspect adjustments."""
    locator = item.get_axes_locator()
    pos = locator(item, renderer) if (locator is not None and renderer is not None) else None
    apply_aspect = getattr(item, "apply_aspect", None)
    if callable(apply_aspect):
        apply_aspect(pos)
    elif pos is not None:
        return pos.frozen()
    return item.get_position(original=False).frozen()


def _resolve_axes_union_bbox(axes: Sequence[Axes], renderer: Any = None) -> mtransforms.Bbox:
    """Return the union of rendered bounding boxes for *axes*."""
    return mtransforms.Bbox.union([_resolve_axes_position(item, renderer) for item in axes])


def _compute_companion_bbox(
    bbox: mtransforms.Bbox,
    *,
    loc: str,
    pad: float,
    width: float,
    length: float | None = None,
) -> mtransforms.Bbox:
    """Compute a companion Axes bounding box next to *bbox*."""
    if loc in {"bottom", "top"}:
        if length is None:
            x0_new, x1_new = bbox.x0, bbox.x1
        else:
            center = (bbox.x0 + bbox.x1) / 2.0
            x0_new = center - length / 2.0
            x1_new = center + length / 2.0
        y0_new = bbox.y0 - pad - width if loc == "bottom" else bbox.y1 + pad
        y1_new = y0_new + width
    else:
        if length is None:
            y0_new, y1_new = bbox.y0, bbox.y1
        else:
            center = (bbox.y0 + bbox.y1) / 2.0
            y0_new = center - length / 2.0
            y1_new = center + length / 2.0
        x0_new = bbox.x0 - pad - width if loc == "left" else bbox.x1 + pad
        x1_new = x0_new + width
    return mtransforms.Bbox.from_extents(x0_new, y0_new, x1_new, y1_new)


class _CompanionAxesLocator:
    """Draw-time axes locator that tracks parent axes across aspect and resize changes."""

    def __init__(
        self,
        parent_axes: Sequence[Axes],
        *,
        loc: str,
        pad: float,
        width: float,
        length: float | None,
        initial_bounds: tuple[float, float, float, float],
    ) -> None:
        self._parent_axes = tuple(parent_axes)
        self._loc = loc
        self._pad = pad
        self._width = width
        self._length = length
        self._initial_bounds = tuple(float(v) for v in initial_bounds)
        self._resolving = False

    def __call__(self, axes: Any, renderer: Any) -> mtransforms.Bbox:
        original = axes.get_position(original=True)
        if not np.allclose(original.bounds, self._initial_bounds, rtol=0.0, atol=1e-12):
            return original.frozen()
        if self._resolving:
            return axes.get_position(original=False).frozen()
        self._resolving = True
        try:
            bbox = _resolve_axes_union_bbox(self._parent_axes, renderer)
            return _compute_companion_bbox(
                bbox,
                loc=self._loc,
                pad=self._pad,
                width=self._width,
                length=self._length,
            )
        finally:
            self._resolving = False


def add_equal_axes(ax, loc, pad, width):
    """
    Add a new Axes with equal height or width next to the original Axes and return that object.

    Parameters
    ----------
    ax : Axes or array_like of Axes
        The original Axes, or can be an array of Axes.

    loc : {'left', 'right', 'bottom', 'top'}
        Position of the new Axes relative to the old Axes.

    pad : float
        Spacing between the new Axes and the old Axes.

    width: float
        When loc='left' or 'right', width represents the width of the new Axes.
        When loc='bottom' or 'top', width represents the height of the new Axes.

    Returns
    -------
    ax_new : Axes
        New Axes object.
    """
    # Whether ax is a single Axes or a group of Axes, get the size and position of ax.
    if isinstance(ax, Axes):
        axes = [ax]
    else:
        axes = list(np.atleast_1d(ax).ravel())
    if not axes:
        raise ValueError("ax must contain at least one matplotlib.axes.Axes instance")
    if not all(isinstance(item, Axes) for item in axes):
        raise TypeError("ax must be a matplotlib.axes.Axes instance or an array-like of Axes")
    fig = axes[0].get_figure()
    if fig is None:
        raise ValueError("All axes must belong to a figure")
    if any(item.get_figure() is not fig for item in axes[1:]):
        raise ValueError("All axes must belong to the same figure")
    if loc not in {"left", "right", "bottom", "top"}:
        raise ValueError(f"Invalid location '{loc}'. Must be one of: 'left', 'right', 'bottom', 'top'")

    pad_val = _finite_float(pad, "pad")
    width_val = _finite_float(width, "width")
    if pad_val < 0.0:
        raise ValueError("pad must be non-negative")
    if width_val <= 0.0:
        raise ValueError("width must be positive")

    bbox = _resolve_axes_union_bbox(axes)
    bbox_new = _compute_companion_bbox(bbox, loc=loc, pad=pad_val, width=width_val)
    ax_new = fig.add_axes(bbox_new.bounds)
    ax_new.set_axes_locator(
        _CompanionAxesLocator(
            axes,
            loc=loc,
            pad=pad_val,
            width=width_val,
            length=None,
            initial_bounds=ax_new.get_position(original=True).bounds,
        )
    )
    return ax_new


def add_centered_axes(
    ax1: Axes,
    ax2: Axes,
    *,
    loc: Literal["left", "right", "bottom", "top"] = "bottom",
    pad: float = 0.02,
    width: float = 0.03,
    length: float | None = None,
) -> Axes:
    """Add an Axes centered across the span of two existing Axes.

    This is useful for a shared colorbar in a two-panel layout. For a
    horizontal Axes below or above the panels, the center is computed from
    the combined ``x0`` and ``x1`` positions. For a vertical Axes, the
    combined ``y0`` and ``y1`` positions are used instead.

    Parameters
    ----------
    ax1, ax2 : matplotlib.axes.Axes
        Axes whose combined outer span defines the center.
    loc : {"left", "right", "bottom", "top"}, default: "bottom"
        Side on which to place the new Axes.
    pad : float, default: 0.02
        Gap from the combined bounding box in figure coordinates.
    width : float, default: 0.03
        Thickness of the new Axes in figure coordinates.
    length : float, optional
        Length of the new Axes in figure coordinates. If omitted, it spans
        the full combined extent of ``ax1`` and ``ax2``.

    Returns
    -------
    matplotlib.axes.Axes
        A new Axes positioned at the requested centered location. It can be
        passed directly as ``cax`` to :meth:`matplotlib.figure.Figure.colorbar`.

    Raises
    ------
    TypeError
        If either input is not a Matplotlib Axes.
    ValueError
        If the two Axes belong to different figures, or a layout parameter
        is invalid.
    """
    if not isinstance(ax1, Axes) or not isinstance(ax2, Axes):
        raise TypeError("ax1 and ax2 must be matplotlib.axes.Axes instances")
    fig = ax1.get_figure()
    if fig is None or ax2.get_figure() is None:
        raise ValueError("ax1 and ax2 must be attached to a figure")
    if fig is not ax2.get_figure():
        raise ValueError("ax1 and ax2 must belong to the same figure")
    if loc not in {"left", "right", "bottom", "top"}:
        raise ValueError("loc must be one of: 'left', 'right', 'bottom', or 'top'")

    pad_val = _finite_float(pad, "pad")
    width_val = _finite_float(width, "width")
    if pad_val < 0.0:
        raise ValueError("pad must be non-negative")
    if width_val <= 0.0:
        raise ValueError("width must be positive")
    length_val: float | None = None
    if length is not None:
        length_val = _finite_float(length, "length")
        if length_val <= 0.0:
            raise ValueError("length must be positive")

    parent_axes = (ax1, ax2)
    bbox = _resolve_axes_union_bbox(parent_axes)
    bbox_new = _compute_companion_bbox(bbox, loc=loc, pad=pad_val, width=width_val, length=length_val)
    ax_new = fig.add_axes(bbox_new.bounds)
    ax_new.set_axes_locator(
        _CompanionAxesLocator(
            parent_axes,
            loc=loc,
            pad=pad_val,
            width=width_val,
            length=length_val,
            initial_bounds=ax_new.get_position(original=True).bounds,
        )
    )
    return ax_new


def create_figure(
    figsize: tuple[float, float] = (12, 8),
    dpi: float = 300,
    subplot_adj: Mapping[str, float] | None = None,
    **kwargs: Any,
) -> Figure:
    """Create a Matplotlib figure with optional subplot-layout adjustments.

    Parameters
    ----------
    figsize : tuple[float, float], default: (12, 8)
        Width and height of the figure in inches.
    dpi : float, default: 300
        Resolution of the figure in dots per inch.
    subplot_adj : Mapping[str, float], optional
        Keyword arguments forwarded to ``figure.subplots_adjust`` on the
        newly created figure (such as ``left``, ``right``, ``top``,
        ``bottom``, ``wspace``, and ``hspace``).
    **kwargs
        Additional keyword arguments forwarded to :func:`matplotlib.pyplot.figure`.

    Returns
    -------
    matplotlib.figure.Figure
        The newly created figure instance.
    """
    figure = plt.figure(figsize=figsize, dpi=dpi, **kwargs)
    if subplot_adj is not None:
        figure.subplots_adjust(**subplot_adj)
    return figure


def createFigure(
    figsize: tuple[float, float] = (12, 8),
    dpi: float = 300,
    subplotAdj: Mapping[str, float] | None = None,
    **kwargs: Any,
) -> Figure:
    """Deprecated alias for :func:`create_figure`."""
    warnings.warn(
        "createFigure is deprecated; use create_figure instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return create_figure(figsize=figsize, dpi=dpi, subplot_adj=subplotAdj, **kwargs)


def _filled_float64_array(values: Any) -> np.ndarray:
    """Convert array-like inputs to float64, filling masked values with NaN."""
    if np.ma.isMaskedArray(values):
        masked = np.ma.asarray(values, dtype=np.float64)
        return np.asarray(masked.filled(np.nan), dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def _filled_bool_array(values: Any) -> np.ndarray:
    """Convert array-like inputs to bool, filling masked values with False."""
    if np.ma.isMaskedArray(values):
        masked = np.ma.asarray(values, dtype=bool)
        return np.asarray(masked.filled(False), dtype=bool)
    return np.asarray(values, dtype=bool)


def _convert_x_to_float(x: Any) -> np.ndarray:
    mask: np.ndarray | None = None
    if np.ma.isMaskedArray(x):
        masked = np.ma.asarray(x)
        mask = np.asarray(np.ma.getmaskarray(masked), dtype=bool)
        values = np.asarray(masked.data)
    else:
        values = np.asarray(x)

    has_mask = mask is not None and bool(np.any(mask))

    if np.issubdtype(values.dtype, np.datetime64):
        result = np.asarray(
            mdates.date2num(values.astype("datetime64[us]").astype(object)),
            dtype=np.float64,
        )
        if mask is not None and has_mask:
            result = result.copy()
            result[mask] = np.nan
        return result

    if values.dtype == object:
        if mask is not None and has_mask:
            valid = ~mask
            result = np.full(values.shape, np.nan, dtype=np.float64)
            if np.any(valid):
                try:
                    result[valid] = np.asarray(mdates.date2num(values[valid]), dtype=np.float64)
                except (TypeError, ValueError):
                    result[valid] = values[valid].astype(np.float64)
            return result
        try:
            return np.asarray(mdates.date2num(values), dtype=np.float64)
        except (TypeError, ValueError):
            pass

    result = values.astype(np.float64, copy=has_mask)
    if mask is not None and has_mask:
        result[mask] = np.nan
    return result


def _sort_segment_by_x(
    x: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x, y1, y2)`` sorted by ascending ``x``, avoiding unnecessary argsort."""
    if x.size <= 1:
        return x, y1, y2
    dx = np.diff(x)
    if np.all(dx >= 0.0):
        return x, y1, y2
    if np.all(dx <= 0.0):
        return x[::-1], y1[::-1], y2[::-1]
    order = np.argsort(x)
    return x[order], y1[order], y2[order]


def _iter_valid_runs(valid: np.ndarray) -> Iterable[slice]:
    indices = np.flatnonzero(valid)
    if indices.size == 0:
        return

    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = np.r_[indices[0], indices[breaks + 1]]
    stops = np.r_[indices[breaks] + 1, indices[-1] + 1]
    for start, stop in zip(starts, stops):
        if stop - start >= 2:
            yield slice(int(start), int(stop))


def _crossing_point(
    x: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    finite: np.ndarray,
    idx_out: int,
    idx_in: int,
) -> tuple[float, float] | None:
    """Linearly interpolate a crossing point between *idx_out* and *idx_in* if ``y1 - y2`` crosses zero."""
    if not (finite[idx_out] and finite[idx_in]):
        return None
    d_out = float(y1[idx_out] - y2[idx_out])
    d_in = float(y1[idx_in] - y2[idx_in])
    if d_out == d_in or d_in == 0.0:
        return None
    if not ((d_out <= 0.0 < d_in) or (d_out >= 0.0 > d_in)):
        return None
    t = -d_out / (d_in - d_out)
    xc = float(x[idx_out] + t * (x[idx_in] - x[idx_out]))
    yc = float(y1[idx_out] + t * (y1[idx_in] - y1[idx_out]))
    if not (np.isfinite(xc) and np.isfinite(yc)):
        return None
    return xc, yc


def _iter_fill_segments(
    x: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    finite: np.ndarray,
    valid: np.ndarray,
    *,
    interpolate: bool,
) -> Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield contiguous fillable ``(x, y1, y2)`` runs, optionally interpolating boundary crossings."""
    indices = np.flatnonzero(valid)
    if indices.size == 0:
        return

    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = np.r_[indices[0], indices[breaks + 1]]
    stops = np.r_[indices[breaks] + 1, indices[-1] + 1]
    n_total = int(x.size)
    for start_raw, stop_raw in zip(starts, stops):
        start = int(start_raw)
        stop = int(stop_raw)
        if not interpolate:
            if stop - start >= 2:
                yield x[start:stop], y1[start:stop], y2[start:stop]
            continue

        left = _crossing_point(x, y1, y2, finite, start - 1, start) if start > 0 else None
        right = _crossing_point(x, y1, y2, finite, stop, stop - 1) if stop < n_total else None
        run_len = (stop - start) + int(left is not None) + int(right is not None)
        if run_len < 2:
            continue

        xr = x[start:stop]
        y1r = y1[start:stop]
        y2r = y2[start:stop]
        if left is not None or right is not None:
            x_parts: list[np.ndarray] = []
            y1_parts: list[np.ndarray] = []
            y2_parts: list[np.ndarray] = []
            if left is not None:
                x_parts.append(np.array([left[0]], dtype=np.float64))
                y1_parts.append(np.array([left[1]], dtype=np.float64))
                y2_parts.append(np.array([left[1]], dtype=np.float64))
            x_parts.append(xr)
            y1_parts.append(y1r)
            y2_parts.append(y2r)
            if right is not None:
                x_parts.append(np.array([right[0]], dtype=np.float64))
                y1_parts.append(np.array([right[1]], dtype=np.float64))
                y2_parts.append(np.array([right[1]], dtype=np.float64))
            xr = np.concatenate(x_parts)
            y1r = np.concatenate(y1_parts)
            y2r = np.concatenate(y2_parts)
        yield xr, y1r, y2r


def _auto_gradient_resolution(ax: Axes, resolution: Any) -> tuple[int, int]:
    if resolution == "auto":
        bbox = ax.get_window_extent()
        nx = max(128, int(np.ceil(bbox.width)))
        ny = max(128, int(np.ceil(bbox.height)))
        return nx, ny

    if np.isscalar(resolution):
        value = int(np.asarray(resolution).item())
        if value < 2:
            raise ValueError("resolution must be at least 2")
        return value, value

    try:
        nx, ny = resolution
    except (TypeError, ValueError) as exc:
        raise ValueError("resolution must be 'auto', an integer, or an (nx, ny) pair") from exc

    nx = int(nx)
    ny = int(ny)
    if nx < 2 or ny < 2:
        raise ValueError("resolution values must be at least 2")
    return nx, ny


def _gradient_segment(
    ax: Axes,
    x: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    *,
    cmap: Any,
    alpha: float,
    nx: int,
    ny: int,
    zorder: float | None,
    interpolation: str,
    edge_mode: Literal["auto", "y1", "y2"],
    bounds: tuple[float, float, float, float] | None = None,
    presorted: bool = False,
) -> tuple[AxesImage, PathPatch]:
    if not presorted:
        x, y1, y2 = _sort_segment_by_x(x, y1, y2)

    if bounds is None:
        xmin, xmax = float(x[0]), float(x[-1])
        ymin = float(min(np.min(y1), np.min(y2)))
        ymax = float(max(np.max(y1), np.max(y2)))
    else:
        xmin, xmax, ymin, ymax = bounds

    if xmin == xmax or ymin == ymax:
        raise ValueError("gradient_fill_between requires non-zero x and y ranges")

    xi = np.linspace(xmin, xmax, nx)
    yi = np.linspace(ymin, ymax, ny)
    y1i = np.interp(xi, x, y1)
    y2i = np.interp(xi, x, y2)

    if edge_mode == "y1":
        lower = y1i
        upper = y2i
    elif edge_mode == "y2":
        lower = y2i
        upper = y1i
    else:
        lower = np.minimum(y1i, y2i)
        upper = np.maximum(y1i, y2i)

    bottom = np.minimum(y1i, y2i)
    top = np.maximum(y1i, y2i)
    span = upper - lower
    eps = np.finfo(float).eps
    safe_span = np.where(
        np.abs(span) > eps,
        span,
        np.where(span < 0.0, -eps, eps),
    )
    values = (yi[:, None] - lower[None, :]) / safe_span[None, :]
    values = np.ma.masked_where(
        (yi[:, None] < bottom[None, :]) | (yi[:, None] > top[None, :]),
        values,
    )
    values = np.ma.clip(values, 0.0, 1.0)

    image_kwargs: dict[str, Any] = {
        "cmap": cmap,
        "interpolation": interpolation,
        "origin": "lower",
        "extent": [xmin, xmax, ymin, ymax],
        "alpha": alpha,
    }
    if zorder is not None:
        image_kwargs["zorder"] = zorder
    image = AxesImage(ax, **image_kwargs)
    image.set_data(values)
    image.autoscale_None()
    ax.add_image(image)

    n_pts = int(x.size)
    vertices = np.empty((2 * n_pts + 1, 2), dtype=np.float64)
    vertices[:n_pts, 0] = x
    vertices[:n_pts, 1] = y1
    vertices[n_pts : 2 * n_pts, 0] = x[::-1]
    vertices[n_pts : 2 * n_pts, 1] = y2[::-1]
    vertices[2 * n_pts] = vertices[0]
    codes = np.full(2 * n_pts + 1, Path.LINETO, dtype=Path.code_type)
    codes[0] = Path.MOVETO
    codes[-1] = Path.CLOSEPOLY
    patch = PathPatch(
        Path(vertices, codes),
        facecolor="none",
        edgecolor="none",
        transform=ax.transData,
    )
    ax.add_patch(patch)
    image.set_clip_path(patch)
    return image, patch


@overload
def gradient_fill_between(
    ax: Axes,
    x: Any,
    y1: Any,
    y2: Any = 0,
    /,
    *,
    where: Any = None,
    interpolate: bool = False,
    cmap: Any = "YlOrBr",
    alpha: float = 1.0,
    resolution: Any = "auto",
    interpolation: str = "bicubic",
    zorder: float | None = None,
    edge_mode: Literal["auto", "y1", "y2"] = "auto",
    label: str | None = None,
) -> GradientFillBetween: ...


@overload
def gradient_fill_between(
    x: Any,
    y1: Any,
    y2: Any = 0,
    /,
    *,
    ax: Axes | None = None,
    where: Any = None,
    interpolate: bool = False,
    cmap: Any = "YlOrBr",
    alpha: float = 1.0,
    resolution: Any = "auto",
    interpolation: str = "bicubic",
    zorder: float | None = None,
    edge_mode: Literal["auto", "y1", "y2"] = "auto",
    label: str | None = None,
) -> GradientFillBetween: ...


def gradient_fill_between(
    *args: Any,
    ax: Axes | None = None,
    y2: Any = 0,
    where: Any = None,
    interpolate: bool = False,
    cmap: Any = "YlOrBr",
    alpha: float = 1.0,
    resolution: Any = "auto",
    interpolation: str = "bicubic",
    zorder: float | None = None,
    edge_mode: Literal["auto", "y1", "y2"] = "auto",
    label: str | None = None,
) -> GradientFillBetween:
    """Fill between two curves with a smooth relative gradient.

    Unlike stacking many ``fill_between`` strips, this draws a single gradient
    image per continuous valid segment and clips it to the polygon bounded by
    ``y1`` and ``y2``. The gradient is relative to the two curves at each x
    position: one boundary is mapped to the low end of the colormap and the
    other boundary to the high end.

    Supported call styles
    ---------------------
    - ``gradient_fill_between(ax, x, y1, y2=0, ...)``
    - ``gradient_fill_between(x, y1, y2=0, ..., ax=ax)``
    - ``gradient_fill_between(x, y1, y2=0, ...)``

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        Target axes. Defaults to ``matplotlib.pyplot.gca()`` when omitted.
    x, y1, y2 : array-like
        Coordinates of the two bounding curves. Datetime-like x values are
        supported.
    where : array-like of bool, optional
        Define where to exclude some horizontal regions from being filled.
        Must have the same shape as ``y1``. Masked entries are treated as
        ``False``. When an explicit ``where`` mask selects no fillable
        segments, an empty :class:`GradientFillBetween` is returned.
    interpolate : bool, default: False
        Relevant only when ``where`` is used and the two curves cross each
        other. When ``True``, linearly interpolate the exact crossing point
        where ``y1 - y2`` changes sign at each run boundary.
    cmap : Colormap or str, default: "YlOrBr"
        Colormap used from the lower relative boundary to the upper boundary.
    alpha : float, default: 1.0
        Overall image alpha.
    resolution : "auto", int, or tuple(int, int), default: "auto"
        Pixel grid used for the clipped gradient. ``"auto"`` follows the
        current axes size in display pixels.
    interpolation : str, default: "bicubic"
        Matplotlib image interpolation mode.
    zorder : float, optional
        Image z-order.
    edge_mode : {"auto", "y1", "y2"}, default: "auto"
        Which curve receives the low end of the colormap. ``"auto"`` uses the
        lower y-value at each x. Use ``"y1"`` or ``"y2"`` when the semantic
        lower-color boundary should follow a named input curve even if curves
        cross.
    label : str, optional
        Legend label for the shaded band. When provided as a non-empty string
        not starting with ``"_"``, a zero-area proxy patch colored with
        ``cmap(0.5)`` and ``alpha`` is registered on ``ax`` so ``ax.legend()``
        displays the band.

    Returns
    -------
    GradientFillBetween
        Container with the created image, clipping-patch, and optional legend
        handle artists.
    """
    axes: Any = ax
    rest = args
    if args and _looks_like_axes(args[0]):
        if axes is not None:
            raise TypeError("gradient_fill_between() received axes both positionally and via ax=")
        axes = args[0]
        rest = args[1:]
    elif (
        axes is None
        and len(args) >= 3
        and not isinstance(args[0], (int, float, np.number, str, bytes))
        and np.ndim(args[0]) == 0
    ):
        raise TypeError("ax must be a matplotlib.axes.Axes instance")

    if len(rest) < 2 or len(rest) > 3:
        raise TypeError(
            f"gradient_fill_between() expects 2..=3 positional data arguments after optional ax, "
            f"got {len(rest)}"
        )

    x, y1 = rest[0], rest[1]
    if len(rest) == 3:
        y2 = rest[2]

    if axes is None:
        axes = plt.gca()
    if not isinstance(axes, Axes):
        raise TypeError("ax must be a matplotlib.axes.Axes instance")
    ax = axes
    if edge_mode not in {"auto", "y1", "y2"}:
        raise ValueError("edge_mode must be one of: 'auto', 'y1', or 'y2'")

    x_raw = _convert_x_to_float(x)
    y1_raw = _filled_float64_array(y1)
    if x_raw.shape != y1_raw.shape:
        raise ValueError("x and y1 must have the same shape")

    x_values = x_raw.ravel()
    y1_values = y1_raw.ravel()
    y2_values = np.broadcast_to(_filled_float64_array(y2), y1_raw.shape).ravel()

    if y2_values.shape != y1_values.shape:
        raise ValueError("y2 must be scalar or have the same shape as y1")

    nx, ny = _auto_gradient_resolution(ax, resolution)
    cmap = mpl.colormaps.get_cmap(cmap) if isinstance(cmap, str) else cmap
    alpha_val = float(alpha)

    finite = np.isfinite(x_values) & np.isfinite(y1_values) & np.isfinite(y2_values)
    if where is not None:
        where_raw = _filled_bool_array(where)
        if where_raw.shape != y1_raw.shape:
            raise ValueError("where must have the same shape as y1")
        valid = finite & where_raw.ravel()
    else:
        valid = finite

    raw_segments = list(
        _iter_fill_segments(
            x_values,
            y1_values,
            y2_values,
            finite,
            valid,
            interpolate=bool(interpolate),
        )
    )

    legend_handle: PathPatch | None = None
    if isinstance(label, str) and label and not label.startswith("_"):
        legend_handle = PathPatch(
            Path(np.empty((0, 2), dtype=np.float64)),
            facecolor=cmap(0.5),
            edgecolor="none",
            alpha=alpha_val,
            label=label,
        )

    if not raw_segments:
        if where is None:
            raise ValueError("gradient_fill_between requires at least two finite points")
        if legend_handle is not None:
            ax.add_patch(legend_handle)
        return GradientFillBetween(images=[], clip_paths=[], legend_handle=legend_handle)

    prepared_runs: list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float, float]]] = []
    overall_xmin = np.inf
    overall_xmax = -np.inf
    overall_ymin = np.inf
    overall_ymax = -np.inf
    for seg_x, seg_y1, seg_y2 in raw_segments:
        xr_vals, y1r_vals, y2r_vals = _sort_segment_by_x(seg_x, seg_y1, seg_y2)
        xmin, xmax = float(xr_vals[0]), float(xr_vals[-1])
        ymin = float(min(np.min(y1r_vals), np.min(y2r_vals)))
        ymax = float(max(np.max(y1r_vals), np.max(y2r_vals)))
        if xmin == xmax or ymin == ymax:
            raise ValueError("gradient_fill_between requires non-zero x and y ranges")
        overall_xmin = min(overall_xmin, xmin)
        overall_xmax = max(overall_xmax, xmax)
        overall_ymin = min(overall_ymin, ymin)
        overall_ymax = max(overall_ymax, ymax)
        prepared_runs.append((xr_vals, y1r_vals, y2r_vals, (xmin, xmax, ymin, ymax)))

    images: list[AxesImage] = []
    clip_paths: list[PathPatch] = []
    for xr_vals, y1r_vals, y2r_vals, run_bounds in prepared_runs:
        image, patch = _gradient_segment(
            ax,
            xr_vals,
            y1r_vals,
            y2r_vals,
            cmap=cmap,
            alpha=alpha_val,
            nx=nx,
            ny=ny,
            zorder=zorder,
            interpolation=interpolation,
            edge_mode=edge_mode,
            bounds=run_bounds,
            presorted=True,
        )
        images.append(image)
        clip_paths.append(patch)

    if legend_handle is not None:
        ax.add_patch(legend_handle)

    ax.update_datalim(
        np.array(
            [[overall_xmin, overall_ymin], [overall_xmax, overall_ymax]],
            dtype=np.float64,
        )
    )
    ax.autoscale_view()

    return GradientFillBetween(images=images, clip_paths=clip_paths, legend_handle=legend_handle)
