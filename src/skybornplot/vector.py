"""Unified curly-vector API and engine surface for Skyborn plots.

Author: Qianye Su <suqianye2000@gmail.com>
Copyright (c) 2025-2026 Qianye Su
Created: 2026-03-01 14:58:56
"""

from __future__ import annotations

from collections.abc import Hashable
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, TypedDict, overload

import matplotlib.pyplot as plt
import numpy as np

from ._adapters import cartopy_vector as _cartopy_adapter
from ._adapters import curly_vector_entry as _entry_adapter
from ._adapters import dataset_vector as _dataset_adapter
from ._adapters import grid_prepare as _grid_prepare_adapter
from ._artists import vector_artists as _artist_helpers
from ._artists.vector_key_artist import CurlyVectorKey
from ._core import geometry as _geometry
from ._core import native as _native_helpers
from ._core import thinning as _thinning
from ._core import vector_engine as _vector_engine
from ._core.result import CurlyVectorPlotSet
from ._shared.axes import _looks_like_axes
from ._shared.coords import (
    _axis_coordinate_1d,
    _axis_is_uniform,
    _coerce_matching_plot_field,
    _extract_meshgrid_axes,
    _filled_array_preserving_float32,
    _filled_float_array,
    _normalize_regular_grid_orientation,
)
from ._shared.optional import GEO_INSTALL_COMMAND, import_optional_dependency
from ._shared.style import (
    _collect_named_kwargs,
    _normalize_artist_alpha,
    _normalize_ncl_preset,
    _normalize_supported_arrowstyle,
    _resolve_curly_anchor_alias,
    _resolve_curly_style_aliases,
)

if TYPE_CHECKING:  # pragma: no cover
    import xarray as xr  # pragma: no cover
    from matplotlib.axes import Axes  # pragma: no cover
    from typing_extensions import Unpack  # pragma: no cover

    class _CurlyVectorOptions(TypedDict, total=False):
        density: Any
        linewidth: Any
        linewidths: Any
        color: Any
        c: Any
        cmap: Any
        norm: Any
        vmin: float | None
        vmax: float | None
        alpha: float | None
        facecolor: Any
        facecolors: Any
        edgecolor: Any
        edgecolors: Any
        rasterized: bool | None
        arrowsize: float
        arrowstyle: str
        transform: Any
        zorder: float | None
        start_points: Any
        integration_direction: str
        grains: Any
        broken_streamlines: bool
        anchor: str | None
        pivot: str | None
        ref_magnitude: float | None
        ref_length: float | None
        ref_length_px: float | None
        min_frac_length: float
        min_distance: float | None
        avoid_overlap: bool
        min_path_distance: float | None
        allow_non_uniform_grid: bool
        ncl_preset: str | None
        min_magnitude: float | None
        max_magnitude: float | None
        cyclic: bool
        polar: bool
        zero_field_label: str | bool | None
        regrid_shape: Any
        curvilinear_regrid_shape: Any
        target_extent: Any
        color_along_curve: bool

    class _CurlyVectorKeyOptions(TypedDict, total=False):
        label: str | None
        description: str | None
        width: float
        height: float
        loc: Literal["lower left", "lower right", "upper left", "upper right"]
        x: float | None
        y: float | None
        coordinates: Literal["axes", "figure", "data", "inches"]
        labelpos: Literal["N", "S", "E", "W"]
        labelsep: float | None
        max_arrow_length: float
        color: Any
        labelcolor: Any
        fontproperties: Any
        angle: float
        zorder: float | None
        arrow_props: dict[str, Any] | None
        patch_props: dict[str, Any] | None
        text_props: dict[str, Any] | None
        padding: float
        margin: float
        reference_speed: float
        center_label: bool | None
        frameon: bool
        show_description: bool
        linewidth: float
        alpha: float
        facecolor: Any
        edgecolor: Any
        arrowstyle: str
        linestyle: Any
        rasterized: bool
        transform: Any
        clip_on: bool


__all__ = [
    "CurlyVectorKey",
    "CurlyVectorPlotSet",
    "curly_vector",
    "curly_vector_key",
]

_display_points_to_data = _geometry._display_points_to_data
_local_display_jacobian = _geometry._local_display_jacobian
_NCLNativeTraceContext = _thinning._NCLNativeTraceContext
_prepare_ncl_display_sampler = _thinning._prepare_ncl_display_sampler
Grid = _vector_engine.Grid

_ARRAY_CURLY_VECTOR_KWARG_NAMES = (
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
    "grains",
    "broken_streamlines",
    "anchor",
    "pivot",
    "ref_magnitude",
    "ref_length",
    "ref_length_px",
    "min_frac_length",
    "min_distance",
    "avoid_overlap",
    "min_path_distance",
    "allow_non_uniform_grid",
    "ncl_preset",
    "min_magnitude",
    "max_magnitude",
    "cyclic",
    "polar",
    "zero_field_label",
    "color_along_curve",
)
_CURLY_VECTOR_NCL_KWARG_NAMES = (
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
    "grains",
    "broken_streamlines",
    "anchor",
    "ref_magnitude",
    "ref_length",
    "ref_length_px",
    "min_frac_length",
    "min_distance",
    "avoid_overlap",
    "min_path_distance",
    "allow_non_uniform_grid",
    "ncl_preset",
    "min_magnitude",
    "max_magnitude",
    "cyclic",
    "polar",
    "zero_field_label",
    "color_along_curve",
)

_extract_curly_vector_dataset_source = _dataset_adapter._extract_curly_vector_dataset_source
_prepare_dataset_style_field = _dataset_adapter._prepare_dataset_style_field

_default_cartopy_target_extent = _cartopy_adapter._default_cartopy_target_extent
_normalize_regrid_shape = _grid_prepare_adapter._normalize_regrid_shape
_is_curvilinear_grid = _grid_prepare_adapter._is_curvilinear_grid
_default_curvilinear_regrid_shape = _grid_prepare_adapter._default_curvilinear_regrid_shape
_maybe_as_scalar_field = _grid_prepare_adapter._maybe_as_scalar_field
_regrid_curvilinear_vectors = _grid_prepare_adapter._regrid_curvilinear_vectors
_extract_regular_grid_from_regridded_vectors = _cartopy_adapter._extract_regular_grid_from_regridded_vectors
_regrid_cartopy_vectors = _cartopy_adapter._regrid_cartopy_vectors

from .nclcurly_core import (
    build_filled_arrow_polygons as _build_filled_arrow_polygons_native,
)
from .nclcurly_core import (
    build_open_arrow_segments as _build_open_arrow_segments_native,
)
from .nclcurly_core import (
    filter_non_overlapping_curves as _filter_non_overlapping_curves_native,
)
from .nclcurly_core import sample_grid_field as _sample_grid_field_native
from .nclcurly_core import sample_grid_field_array as _sample_grid_field_array_native
from .nclcurly_core import (
    thin_display_candidates as _thin_ncl_display_candidates_native,
)
from .nclcurly_core import thin_mapped_candidates as _thin_ncl_mapped_candidates_native
from .nclcurly_core import trace_ncl_direction as _trace_ncl_direction_native
from .nclcurly_core import trace_ncl_glyphs_batch as _trace_ncl_glyphs_batch_native
from .nclcurly_core import validate_display_curve as _validate_display_curve_native


def _resolve_default_ncl_preset(x, y, allow_non_uniform_grid, ncl_preset):
    preset = _normalize_ncl_preset(ncl_preset)
    if preset is not None:
        return True if preset == "profile" else allow_non_uniform_grid, preset

    x_axis = _axis_coordinate_1d(x, "x")
    y_axis = _axis_coordinate_1d(y, "y")
    if x_axis is None or y_axis is None:
        return allow_non_uniform_grid, preset

    if not _axis_is_uniform(x_axis) or not _axis_is_uniform(y_axis):
        return True, "profile"
    return allow_non_uniform_grid, preset


def _infer_profile_ncl_ref_magnitude(u, v, percentile=97.0):
    """Estimate a conservative reference magnitude for lat-pressure sections."""
    magnitude = np.hypot(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
    valid = magnitude[np.isfinite(magnitude)]
    valid = valid[valid > 0.0]

    if valid.size == 0:
        return None

    ref_magnitude = float(np.nanpercentile(valid, float(percentile)))
    if not np.isfinite(ref_magnitude) or ref_magnitude <= 0.0:
        ref_magnitude = float(np.nanmax(valid))

    return ref_magnitude if np.isfinite(ref_magnitude) and ref_magnitude > 0.0 else None


def _apply_ncl_preset_defaults(
    ncl_preset,
    allow_non_uniform_grid,
    ref_magnitude,
    ref_length,
    min_distance,
    u,
    v,
):
    """Apply optional NCL-style presets without changing the global defaults."""
    preset = _normalize_ncl_preset(ncl_preset)
    if preset != "profile":
        return allow_non_uniform_grid, ref_magnitude, ref_length, min_distance, preset

    allow_non_uniform_grid = True
    if ref_magnitude is None:
        ref_magnitude = _infer_profile_ncl_ref_magnitude(u, v)
    if ref_length is None:
        ref_length = 0.06

    return allow_non_uniform_grid, ref_magnitude, ref_length, min_distance, preset


def _regrid_non_uniform_vectors_to_uniform(
    x: Any, y: Any, u: Any, v: Any, *scalars: Any
) -> tuple[np.ndarray, ...]:
    RegularGridInterpolator = import_optional_dependency(
        "scipy.interpolate",
        attr="RegularGridInterpolator",
        feature="non-uniform grid support",
        install_command=GEO_INSTALL_COMMAND,
    )

    x_axis, y_axis = _extract_meshgrid_axes(x, y)
    u_values = _filled_float_array(u)
    v_values = _filled_float_array(v)
    scalar_values = [_filled_float_array(field) for field in scalars]
    expected_shape = (y_axis.size, x_axis.size)
    if u_values.shape != expected_shape or v_values.shape != expected_shape:
        raise ValueError(f"u and v must match the non-uniform grid shape {expected_shape}")
    for scalar_field in scalar_values:
        if scalar_field.shape != expected_shape:
            raise ValueError(
                f"Non-uniform scalar style fields must match the source vector-grid shape {expected_shape}"
            )

    x_sorted = x_axis
    y_sorted = y_axis
    u_sorted = u_values
    v_sorted = v_values
    scalar_sorted = scalar_values

    if x_sorted.size > 1:
        x_diffs = np.diff(x_sorted)
        if not np.all(x_diffs > 0):
            x_idx = np.argsort(x_sorted)
            x_sorted = x_sorted[x_idx]
            u_sorted = u_sorted[:, x_idx]
            v_sorted = v_sorted[:, x_idx]
            scalar_sorted = [field[:, x_idx] for field in scalar_sorted]
            if not np.all(np.diff(x_sorted) > 0):
                raise ValueError("x coordinates must be strictly monotonic after sorting")
    if y_sorted.size > 1:
        y_diffs = np.diff(y_sorted)
        if not np.all(y_diffs > 0):
            y_idx = np.argsort(y_sorted)
            y_sorted = y_sorted[y_idx]
            u_sorted = u_sorted[y_idx, :]
            v_sorted = v_sorted[y_idx, :]
            scalar_sorted = [field[y_idx, :] for field in scalar_sorted]
            if not np.all(np.diff(y_sorted) > 0):
                raise ValueError("y coordinates must be strictly monotonic after sorting")

    x_uniform = np.linspace(float(x_sorted[0]), float(x_sorted[-1]), x_sorted.size)
    y_uniform = np.linspace(float(y_sorted[0]), float(y_sorted[-1]), y_sorted.size)
    X_uniform, Y_uniform = np.meshgrid(x_uniform, y_uniform, indexing="xy")
    points = np.column_stack([Y_uniform.ravel(), X_uniform.ravel()])

    fields = (u_sorted, v_sorted, *scalar_sorted)
    stacked = np.stack(fields, axis=-1)
    interp = RegularGridInterpolator(
        (y_sorted, x_sorted),
        stacked,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    interpolated = interp(points).reshape(Y_uniform.shape + (len(fields),))
    u_uniform = np.ascontiguousarray(interpolated[..., 0])
    v_uniform = np.ascontiguousarray(interpolated[..., 1])
    scalar_uniform = [np.ascontiguousarray(interpolated[..., 2 + idx]) for idx in range(len(scalar_sorted))]
    return (x_uniform, y_uniform, u_uniform, v_uniform, *scalar_uniform)


def _array_curly_vector(
    axes: Any,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    density: Any = 1,
    linewidth: Any = None,
    linewidths: Any = None,
    color: Any = None,
    c: Any = None,
    cmap: Any = None,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    alpha: float | None = None,
    facecolor: Any = None,
    facecolors: Any = None,
    edgecolor: Any = None,
    edgecolors: Any = None,
    rasterized: bool | None = None,
    arrowsize: float = 1,
    arrowstyle: str = "->",
    transform: Any = None,
    zorder: float | None = None,
    start_points: Any = None,
    integration_direction: str = "both",
    grains: Any = 15,
    broken_streamlines: bool = True,
    allow_non_uniform_grid: bool = False,
    anchor: str | None = None,
    pivot: str | None = None,
    ref_magnitude: float | None = None,
    ref_length: float | None = None,
    ref_length_px: float | None = None,
    min_frac_length: float = 0.0,
    min_distance: float | None = None,
    avoid_overlap: bool = False,
    min_path_distance: float | None = None,
    ncl_preset: str | None = None,
    min_magnitude: float | None = None,
    max_magnitude: float | None = None,
    cyclic: bool = False,
    polar: bool = False,
    zero_field_label: str | bool | None = None,
    color_along_curve: bool = False,
    *,
    regridded: bool = False,
) -> CurlyVectorPlotSet:
    """
    Draw NCL-like curved vector glyphs for a 2D vector flow.

    Parameters
    ----------
    x, y : 1D/2D arrays
        Evenly spaced strictly increasing arrays to make a grid.  If 2D, all
        rows of *x* must be equal and all columns of *y* must be equal; i.e.,
        they must be as if generated by ``np.meshgrid(x_1d, y_1d)``.
        For non-uniform grids (e.g., vertical profiles), set allow_non_uniform_grid=True.
    u, v : 2D arrays
        *x* and *y*-velocities. The number of rows and columns must match
        the length of *y* and *x*, respectively.
    density : float or (float, float)
        Controls the closeness of streamlines. When ``density = 1``, the domain
        is divided into a 30x30 grid. *density* linearly scales this grid.
        Each cell in the grid can have, at most, one traversing streamline.
        For different densities in each direction, use a tuple
        (density_x, density_y).
    linewidth : float or 2D array
        The width of the streamlines. With a 2D array the line width can be
        varied across the grid. The array must have the same shape as *u*
        and *v*.
    linewidths : float or 2D array, optional
        Matplotlib ``quiver``-style alias for ``linewidth``.
    color : color or 2D array
        The streamline color. If given an array, its values are converted to
        colors using *cmap* and *norm*.  The array must have the same shape
        as *u* and *v*.
    c : color or 2D array, optional
        Matplotlib-style alias for ``color``.
    cmap, norm
        Data normalization and colormapping parameters for *color*; only used
        if *color* is an array of floats. See `~.Axes.imshow` for a detailed
        description.
    vmin, vmax : float, optional
        Lower and upper normalization bounds used when ``color``/``c`` is a
        scalar field and ``norm`` is omitted.
    alpha : float, optional
        Matplotlib artist alpha applied to both the curved shafts and the
        arrow heads.
    facecolor, edgecolor : color-like, optional
        Explicit arrow-head fill and edge colors, similar to
        ``matplotlib.pyplot.quiver``. These mainly affect the filled
        ``arrowstyle="-|>"`` head. When omitted, the resolved shaft color is
        reused. Open ``"->"`` heads remain line-based and therefore ignore
        ``facecolor``.
    facecolors, edgecolors : color-like, optional
        Matplotlib-style aliases for ``facecolor`` and ``edgecolor``.
    rasterized : bool, optional
        Whether to rasterize the generated curly-vector artists when exporting
        to vector formats such as PDF or SVG. This changes output rendering,
        not the underlying curly-vector algorithm.
    arrowsize : float
        Scaling factor for the arrow size.
    arrowstyle : str
        Supported arrow-head style. Use ``"->"`` for the open NCL-like line
        head (rendered as a continuous 3-vertex V-polyline with
        ``capstyle="butt"`` and ``joinstyle="round"`` so the apex closes
        cleanly) or ``"-|>"`` for a filled triangular head.
    transform : Transform, optional
        Coordinate transformation for the plot. Defaults to axes.transData.
    zorder : float
        The zorder of the streamlines and arrows.
        Artists with lower zorder values are drawn first.
    start_points : (N, 2) array
        Coordinates of starting points for the streamlines in data coordinates
        (the same coordinates as the *x* and *y* arrays).
    integration_direction : {'forward', 'backward', 'both'}, default: 'both'
        Integrate the streamline in forward, backward or both directions.
    grains : int, default: 15
        Deprecated compatibility parameter retained for existing callers. The
        NCL-like renderer does not use streamline grains; non-default values
        emit a ``FutureWarning``. Use ``density`` and ``min_distance`` to
        control glyph placement.
    broken_streamlines : boolean, default: True
        Deprecated compatibility parameter retained for existing callers. The
        NCL-like renderer draws independent curved glyphs and does not use a
        Matplotlib-style streamline occupancy mask; ``False`` emits a
        ``FutureWarning``.
    allow_non_uniform_grid : boolean, default: False
        If True, allows non-uniform grids like vertical profiles. The function
        will attempt to create a uniform interpolation grid for streamline calculation.
    anchor : {'tail', 'center', 'head'} or None, default: None
        Anchor point for the NCL-like curved-glyph renderer. If omitted, the anchor is
        inferred from ``integration_direction``: ``'forward'`` -> ``'tail'``,
        ``'backward'`` -> ``'head'``, ``'both'`` -> ``'center'``.
    pivot : {'tail', 'mid', 'middle', 'tip'} or None, default: None
        Matplotlib ``quiver``-style alias for ``anchor``. ``'mid'`` and
        ``'middle'`` map to ``'center'`` and ``'tip'`` maps to ``'head'``.
    ref_magnitude : float or None, default: None
        Reference magnitude used when mapping a
        physical vector magnitude to a display-space glyph length. If omitted,
        the maximum field magnitude is used.
    ref_length : float or None, default: None
        Reference glyph length as a fraction of the axes width for
        the NCL-like curved-glyph renderer. If omitted, a NCL-like default scaled by
        ``arrowsize`` is used. Mutually exclusive with ``ref_length_px``.
    ref_length_px : float or None, default: None
        Reference glyph length in absolute display pixels for cross-figure comparison.
        When specified, vectors with magnitude equal to ``ref_magnitude`` will be
        rendered with this exact pixel length, regardless of figure size or axes width.
        This enables consistent visual comparison of vector magnitudes across different
        plots, subplots, or figure sizes. Takes priority over ``ref_length`` if both
        are provided.
    min_frac_length : float, default: 0.0
        Minimum glyph length as a fraction of the reference length for
        the NCL-like curved-glyph renderer.
    min_distance : float or None, default: None
        Minimum glyph-center spacing as a fraction of the axes width for
        the NCL-like curved-glyph renderer. If omitted, it is inferred from ``density``.
    avoid_overlap : bool, default: False
        When ``True``, enable display-space path-overlap and collision avoidance
        in deterministic scan order. Colliding curves are culled rather than
        shortened so surviving glyphs keep quantitative length agreement with
        :class:`CurlyVectorKey`. When ``min_path_distance`` is omitted, a
        clearance is derived from the resolved candidate spacing.
    min_path_distance : float or None, default: None
        Explicit minimum clearance between rendered glyph curves as a normalized
        viewport fraction (``>= 0.0``). Values ``> 0.0`` enable collision
        culling and ``0.0`` disables it.
    ncl_preset : {None, 'profile'}, default: None
        Optional preset override for NCL-like glyph tuning. In most cases you
        can leave this as ``None``: regular lat-lon map grids keep the default
        map-style tuning, while non-uniform/profile-like grids are
        automatically promoted to the conservative ``'profile'`` preset.
    zero_field_label : str or bool or None, default: None
        Centered axes annotation rendered when zero valid/in-range vectors are
        plotted. ``True`` renders ``"ZERO FIELD"``; a non-empty string renders
        that custom text.
    color_along_curve : bool, default: False
        When ``True`` and ``color``/``c`` is a 2D scalar field, sample the
        scalar field at every curve vertex and color each curved shaft segment
        continuously along the trajectory (with arrow heads colored by their
        tip vertex scalar). When ``False`` (default), each glyph uses a single
        color sampled at its anchor center.

    Returns
    -------
    CurlyVectorPlotSet
        Container object with attributes

        - ``lines``: `.LineCollection` of streamlines

        - ``arrows``: tuple of the actual filled arrow-head patches added to
          the axes. Open ``"->"`` arrow styles append continuous 3-vertex
          V-polylines directly into ``lines`` (with ``capstyle="butt"`` and
          ``joinstyle="round"``) and therefore return an empty tuple.
    """
    color, linewidth, facecolor, edgecolor, vmin, vmax = _resolve_curly_style_aliases(
        color=color,
        c=c,
        linewidth=linewidth,
        linewidths=linewidths,
        facecolor=facecolor,
        facecolors=facecolors,
        edgecolor=edgecolor,
        edgecolors=edgecolors,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
    )

    if polar:
        u, v = _vector_engine._convert_polar_to_cartesian(u, v)
        polar = False

    allow_non_uniform_grid, ncl_preset = _resolve_default_ncl_preset(
        x=x,
        y=y,
        allow_non_uniform_grid=allow_non_uniform_grid,
        ncl_preset=ncl_preset,
    )

    allow_non_uniform_grid, ref_magnitude, ref_length, min_distance, ncl_preset = _apply_ncl_preset_defaults(
        ncl_preset=ncl_preset,
        allow_non_uniform_grid=allow_non_uniform_grid,
        ref_magnitude=ref_magnitude,
        ref_length=ref_length,
        min_distance=min_distance,
        u=u,
        v=v,
    )
    arrowstyle = _normalize_supported_arrowstyle(arrowstyle)
    alpha = _normalize_artist_alpha(alpha)
    anchor = _resolve_curly_anchor_alias(anchor, pivot)

    if not allow_non_uniform_grid:
        x, y, u, v, color, linewidth = _normalize_regular_grid_orientation(
            x,
            y,
            u,
            v,
            color=color,
            linewidth=linewidth,
        )

    # Handle non-uniform grids by creating a uniform interpolation grid
    if allow_non_uniform_grid:
        expected_shape = np.shape(u)
        color_field, color_is_field = _coerce_matching_plot_field(color, expected_shape)
        linewidth_field, linewidth_is_field = _coerce_matching_plot_field(linewidth, expected_shape)
        if color_field is None and color_is_field:
            raise ValueError("If 'color' is given, it must match the shape of the (x, y) grid")
        if linewidth_field is None and linewidth_is_field:
            raise ValueError("If 'linewidth' is given, it must match the shape of the (x, y) grid")

        uniform_regridded = _regrid_non_uniform_vectors_to_uniform(
            x,
            y,
            u,
            v,
            *([field for field in (color_field, linewidth_field) if field is not None]),
        )
        x, y, u, v, *scalar_fields = uniform_regridded
        scalar_iter = iter(scalar_fields)
        if color_field is not None:
            color = next(scalar_iter)
        if linewidth_field is not None:
            linewidth = next(scalar_iter)

    return _curly_vector_ncl(
        axes,
        x,
        y,
        u,
        v,
        **_collect_named_kwargs(locals(), _CURLY_VECTOR_NCL_KWARG_NAMES),
        regridded=regridded,
    )


def _curly_vector_ncl(
    axes,
    x,
    y,
    u,
    v,
    density=1,
    linewidth=None,
    color=None,
    vmin=None,
    vmax=None,
    cmap=None,
    norm=None,
    alpha=None,
    facecolor=None,
    edgecolor=None,
    rasterized=None,
    arrowsize=1,
    arrowstyle="->",
    transform=None,
    zorder=None,
    start_points=None,
    integration_direction="both",
    grains=15,
    broken_streamlines=True,
    anchor=None,
    ref_magnitude=None,
    ref_length=None,
    ref_length_px=None,
    min_frac_length=0.0,
    min_distance=None,
    avoid_overlap=False,
    min_path_distance=None,
    allow_non_uniform_grid=False,
    ncl_preset=None,
    min_magnitude=None,
    max_magnitude=None,
    cyclic=False,
    polar=False,
    zero_field_label=None,
    color_along_curve=False,
    *,
    regridded: bool = False,
    existing_result=None,
):
    if existing_result is None:
        if polar:
            u, v = _vector_engine._convert_polar_to_cartesian(u, v)
            polar = False
        if cyclic:
            x, y, u, v, color, linewidth, cyclic = _vector_engine._strip_closed_cyclic_column(
                x, y, u, v, color=color, linewidth=linewidth
            )
    sample_grid_field_fn = partial(
        _native_helpers._call_native_sample_grid_field,
        _sample_grid_field_native,
    )
    native_open_builder = partial(
        _native_helpers._call_native_build_open_arrow_segments,
        _build_open_arrow_segments_native,
    )
    native_filled_builder = partial(
        _native_helpers._call_native_build_filled_arrow_polygons,
        _build_filled_arrow_polygons_native,
    )
    build_open_arrow_segments_batch_fn = partial(
        _artist_helpers._build_open_arrow_segments_batch,
        build_open_arrow_segments_batch_fn=native_open_builder,
    )
    build_filled_arrow_polygons_batch_fn = partial(
        _artist_helpers._build_filled_arrow_polygons_batch,
        build_filled_arrow_polygons_batch_fn=native_filled_builder,
        display_points_to_data_fn=_display_points_to_data,
    )

    def sample_grid_field_array(grid, field, points):
        points = np.asarray(points, dtype=float)
        if points.ndim == 1:
            points = points[np.newaxis, :]
        if len(points) == 0:
            return np.empty(0, dtype=float)
        return _native_helpers._call_native_sample_grid_field_array(
            _sample_grid_field_array_native,
            grid,
            field,
            points,
            (len(points),),
        )

    thin_mapped_candidates = partial(
        _native_helpers._call_native_thin_ncl_mapped_candidates,
        _thin_ncl_mapped_candidates_native,
    )
    thin_display_candidates = partial(
        _native_helpers._call_native_thin_ncl_display_candidates,
        _thin_ncl_display_candidates_native,
        isotropic=False,
    )
    select_ncl_centers_fn = partial(
        _vector_engine._select_ncl_centers,
        sample_grid_field_array=sample_grid_field_array,
        thin_ncl_mapped_candidates=thin_mapped_candidates,
        thin_ncl_display_candidates=thin_display_candidates,
    )
    build_ncl_curve_fn = partial(
        _vector_engine._build_ncl_curve,
        trace_ncl_curve_fn=_trace_ncl_curve_with_display,
        evaluate_ncl_display_curve_fn=lambda curve, transform, viewport=None, display_curve=None: (
            (
                display_curve,
                False,
            )
            if display_curve is not None
            and len(curve) >= 2
            and _validate_display_curve(display_curve, viewport)
            else (None, False)
        ),
    )
    trace_ncl_glyphs_batch_fn = partial(
        _native_helpers._call_native_trace_ncl_glyphs_batch,
        _trace_ncl_glyphs_batch_native,
    )
    filter_non_overlapping_curves_fn = partial(
        _native_helpers._call_native_filter_non_overlapping_curves,
        _filter_non_overlapping_curves_native,
    )
    plot_args = _collect_named_kwargs(locals(), _CURLY_VECTOR_NCL_KWARG_NAMES)
    rebuild = None
    if existing_result is None:
        # Retain only plot arguments. The native adapters above are local to a
        # render and need not be serialised when a Figure is pickled.
        rebuild = partial(
            _curly_vector_ncl,
            axes,
            x,
            y,
            u=u,
            v=v,
            regridded=regridded,
            **plot_args,
        )
    return _vector_engine._curly_vector_ncl_impl(
        axes=axes,
        x=x,
        y=y,
        u=u,
        v=v,
        **plot_args,
        regridded=regridded,
        existing_result=existing_result,
        rebuild=rebuild,
        grid_cls=Grid,
        prepare_ncl_display_sampler_fn=_prepare_ncl_display_sampler,
        prepare_ncl_native_trace_context_fn=_prepare_ncl_native_trace_context,
        select_ncl_centers_fn=select_ncl_centers_fn,
        build_ncl_curve_fn=build_ncl_curve_fn,
        sample_grid_field_fn=sample_grid_field_fn,
        build_open_arrow_segments_batch_fn=build_open_arrow_segments_batch_fn,
        build_filled_arrow_polygons_batch_fn=build_filled_arrow_polygons_batch_fn,
        display_points_to_data_fn=_display_points_to_data,
        trace_ncl_glyphs_batch_fn=trace_ncl_glyphs_batch_fn,
        filter_non_overlapping_curves_fn=filter_non_overlapping_curves_fn,
        result_cls=CurlyVectorPlotSet,
    )


def _prepare_ncl_native_trace_context(grid, u, v, viewport, display_sampler):
    if display_sampler is None:
        return None
    return _NCLNativeTraceContext(
        grid=grid,
        u=u,
        v=v,
        viewport=viewport,
        display_sampler=display_sampler,
    )


def _trace_ncl_curve_with_display(
    start_point,
    total_length_px,
    anchor,
    grid,
    u,
    v,
    transform,
    step_px,
    speed_scale,
    viewport,
    display_sampler=None,
    native_trace_context=None,
):
    del transform
    if total_length_px <= 0:
        return None

    if anchor == "center":
        backward = _trace_ncl_direction_with_display(
            start_point,
            total_length_px / 2.0,
            -1.0,
            grid,
            u,
            v,
            step_px,
            speed_scale,
            viewport,
            display_sampler=display_sampler,
            native_trace_context=native_trace_context,
        )
        forward = _trace_ncl_direction_with_display(
            start_point,
            total_length_px / 2.0,
            1.0,
            grid,
            u,
            v,
            step_px,
            speed_scale,
            viewport,
            display_sampler=display_sampler,
            native_trace_context=native_trace_context,
        )
        if backward is None and forward is None:
            return None
        if backward is None:
            return forward
        if forward is None:
            curve, display_curve = backward
            return curve[::-1], display_curve[::-1]

        backward_curve, backward_display = backward
        forward_curve, forward_display = forward
        return (
            np.vstack([backward_curve[::-1], forward_curve[1:]]),
            np.vstack([backward_display[::-1], forward_display[1:]]),
        )

    if anchor == "tail":
        return _trace_ncl_direction_with_display(
            start_point,
            total_length_px,
            1.0,
            grid,
            u,
            v,
            step_px,
            speed_scale,
            viewport,
            display_sampler=display_sampler,
            native_trace_context=native_trace_context,
        )

    backward = _trace_ncl_direction_with_display(
        start_point,
        total_length_px,
        -1.0,
        grid,
        u,
        v,
        step_px,
        speed_scale,
        viewport,
        display_sampler=display_sampler,
        native_trace_context=native_trace_context,
    )
    if backward is None:
        return None
    curve, display_curve = backward
    return curve[::-1], display_curve[::-1]


def _trace_ncl_direction_with_display(
    start_point,
    max_length_px,
    direction_sign,
    grid,
    u,
    v,
    step_px,
    speed_scale,
    viewport,
    display_sampler=None,
    native_trace_context=None,
):
    start_point = np.asarray(start_point, dtype=float)
    if native_trace_context is None and display_sampler is not None:
        native_trace_context = _prepare_ncl_native_trace_context(
            grid=grid,
            u=u,
            v=v,
            viewport=viewport,
            display_sampler=display_sampler,
        )
    return _native_helpers._call_native_trace_ncl_direction_with_display(
        _trace_ncl_direction_native,
        native_trace_context,
        start_point,
        max_length_px,
        direction_sign,
        step_px,
        speed_scale,
    )


def _validate_display_curve(display_curve, viewport):
    return _native_helpers._call_native_validate_display_curve(
        _validate_display_curve_native,
        display_curve,
        viewport,
    )


def _prepare_curly_vector_dataset_inputs(
    ax,
    x,
    y,
    u,
    v,
    transform,
    regrid_shape,
    curvilinear_regrid_shape,
    target_extent,
    color,
    linewidth,
    density,
    **overrides,
):
    return _entry_adapter._prepare_vector_inputs(
        ax,
        x,
        y,
        u,
        v,
        transform,
        regrid_shape,
        curvilinear_regrid_shape,
        target_extent,
        color,
        linewidth,
        density,
        regrid_curvilinear_vectors_fn=_regrid_curvilinear_vectors,
        regrid_cartopy_vectors_fn=_regrid_cartopy_vectors,
        **overrides,
    )


def _curly_vector_from_dataset(
    ds: xr.Dataset,
    x: Hashable | None = None,
    y: Hashable | None = None,
    u: Hashable | None = None,
    v: Hashable | None = None,
    ax: Axes | None = None,
    density: Any = 1,
    linewidth: Any = None,
    linewidths: Any = None,
    color: Any = None,
    c: Any = None,
    cmap: Any = None,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    alpha: float | None = None,
    facecolor: Any = None,
    facecolors: Any = None,
    edgecolor: Any = None,
    edgecolors: Any = None,
    rasterized: bool | None = None,
    arrowsize=1,
    arrowstyle="->",
    transform: Any = None,
    zorder: float | None = None,
    start_points: Any = None,
    integration_direction="both",
    grains=15,
    broken_streamlines=True,
    anchor: str | None = None,
    pivot: str | None = None,
    ref_magnitude: float | None = None,
    ref_length: float | None = None,
    ref_length_px: float | None = None,
    min_frac_length=0.0,
    min_distance: float | None = None,
    avoid_overlap: bool = False,
    min_path_distance: float | None = None,
    allow_non_uniform_grid: bool = False,
    ncl_preset: str | None = None,
    min_magnitude: float | None = None,
    max_magnitude: float | None = None,
    cyclic: bool = False,
    polar: bool = False,
    zero_field_label: str | bool | None = None,
    regrid_shape: Any = None,
    curvilinear_regrid_shape: Any = None,
    target_extent: Any = None,
    isel: Any = None,
    color_along_curve: bool = False,
) -> CurlyVectorPlotSet:
    """Plot NCL-like curly vectors from an xarray dataset."""
    return _entry_adapter._curly_vector_from_dataset_impl(
        ds,
        x,
        y,
        u,
        v,
        ax=ax,
        density=density,
        linewidth=linewidth,
        linewidths=linewidths,
        color=color,
        c=c,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        alpha=alpha,
        facecolor=facecolor,
        facecolors=facecolors,
        edgecolor=edgecolor,
        edgecolors=edgecolors,
        rasterized=rasterized,
        arrowsize=arrowsize,
        arrowstyle=arrowstyle,
        transform=transform,
        zorder=zorder,
        start_points=start_points,
        integration_direction=integration_direction,
        grains=grains,
        broken_streamlines=broken_streamlines,
        anchor=anchor,
        pivot=pivot,
        ref_magnitude=ref_magnitude,
        ref_length=ref_length,
        ref_length_px=ref_length_px,
        min_frac_length=min_frac_length,
        min_distance=min_distance,
        avoid_overlap=avoid_overlap,
        min_path_distance=min_path_distance,
        allow_non_uniform_grid=allow_non_uniform_grid,
        ncl_preset=ncl_preset,
        min_magnitude=min_magnitude,
        max_magnitude=max_magnitude,
        cyclic=cyclic,
        polar=polar,
        zero_field_label=zero_field_label,
        regrid_shape=regrid_shape,
        curvilinear_regrid_shape=curvilinear_regrid_shape,
        target_extent=target_extent,
        isel=isel,
        color_along_curve=color_along_curve,
        resolve_curly_style_aliases_fn=_resolve_curly_style_aliases,
        extract_curly_vector_dataset_source_fn=_extract_curly_vector_dataset_source,
        prepare_dataset_style_field_fn=_prepare_dataset_style_field,
        gca_fn=plt.gca,
        prepare_curly_vector_dataset_inputs_fn=_prepare_curly_vector_dataset_inputs,
        collect_named_kwargs_fn=_collect_named_kwargs,
        array_curly_vector_kwarg_names=_ARRAY_CURLY_VECTOR_KWARG_NAMES,
        array_curly_vector_fn=_array_curly_vector,
    )


def _curly_vector_from_arrays(
    ax: Axes,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    density: Any = 1,
    linewidth: Any = None,
    linewidths: Any = None,
    color: Any = None,
    c: Any = None,
    cmap: Any = None,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    alpha: float | None = None,
    facecolor: Any = None,
    facecolors: Any = None,
    edgecolor: Any = None,
    edgecolors: Any = None,
    rasterized: bool | None = None,
    arrowsize=1,
    arrowstyle="->",
    transform: Any = None,
    zorder: float | None = None,
    start_points: Any = None,
    integration_direction="both",
    grains=15,
    broken_streamlines=True,
    anchor: str | None = None,
    pivot: str | None = None,
    ref_magnitude: float | None = None,
    ref_length: float | None = None,
    ref_length_px: float | None = None,
    min_frac_length=0.0,
    min_distance: float | None = None,
    avoid_overlap: bool = False,
    min_path_distance: float | None = None,
    allow_non_uniform_grid: bool = False,
    ncl_preset: str | None = None,
    min_magnitude: float | None = None,
    max_magnitude: float | None = None,
    cyclic: bool = False,
    polar: bool = False,
    zero_field_label: str | bool | None = None,
    regrid_shape: Any = None,
    curvilinear_regrid_shape: Any = None,
    target_extent: Any = None,
    color_along_curve: bool = False,
) -> CurlyVectorPlotSet:
    """Array-input adapter that preserves Cartopy and curvilinear support."""
    return _entry_adapter._curly_vector_from_arrays_impl(
        ax,
        x,
        y,
        u,
        v,
        density=density,
        linewidth=linewidth,
        linewidths=linewidths,
        color=color,
        c=c,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        alpha=alpha,
        facecolor=facecolor,
        facecolors=facecolors,
        edgecolor=edgecolor,
        edgecolors=edgecolors,
        rasterized=rasterized,
        arrowsize=arrowsize,
        arrowstyle=arrowstyle,
        transform=transform,
        zorder=zorder,
        start_points=start_points,
        integration_direction=integration_direction,
        grains=grains,
        broken_streamlines=broken_streamlines,
        anchor=anchor,
        pivot=pivot,
        ref_magnitude=ref_magnitude,
        ref_length=ref_length,
        ref_length_px=ref_length_px,
        min_frac_length=min_frac_length,
        min_distance=min_distance,
        avoid_overlap=avoid_overlap,
        min_path_distance=min_path_distance,
        allow_non_uniform_grid=allow_non_uniform_grid,
        ncl_preset=ncl_preset,
        min_magnitude=min_magnitude,
        max_magnitude=max_magnitude,
        cyclic=cyclic,
        polar=polar,
        zero_field_label=zero_field_label,
        regrid_shape=regrid_shape,
        curvilinear_regrid_shape=curvilinear_regrid_shape,
        target_extent=target_extent,
        color_along_curve=color_along_curve,
        resolve_curly_style_aliases_fn=_resolve_curly_style_aliases,
        asarray_fn=_filled_array_preserving_float32,
        prepare_curly_vector_dataset_inputs_fn=_prepare_curly_vector_dataset_inputs,
        collect_named_kwargs_fn=_collect_named_kwargs,
        array_curly_vector_kwarg_names=_ARRAY_CURLY_VECTOR_KWARG_NAMES,
        array_curly_vector_fn=_array_curly_vector,
    )


_CURLY_VECTOR_OMIT_WHEN_NONE = (
    "ds",
    "x",
    "y",
    "u",
    "v",
    "ax",
    "isel",
    "color",
    "c",
    "linewidth",
    "linewidths",
    "facecolor",
    "facecolors",
    "edgecolor",
    "edgecolors",
    "norm",
    "vmin",
    "vmax",
)


@overload
def curly_vector(
    ax: Axes,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    /,
    **kwargs: Unpack[_CurlyVectorOptions],
) -> CurlyVectorPlotSet: ...


@overload
def curly_vector(
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    /,
    *,
    ax: Axes | None = None,
    **kwargs: Unpack[_CurlyVectorOptions],
) -> CurlyVectorPlotSet: ...


@overload
def curly_vector(
    ax: Axes,
    u: xr.DataArray,
    v: xr.DataArray,
    /,
    **kwargs: Unpack[_CurlyVectorOptions],
) -> CurlyVectorPlotSet: ...


@overload
def curly_vector(
    u: xr.DataArray,
    v: xr.DataArray,
    /,
    *,
    ax: Axes | None = None,
    **kwargs: Unpack[_CurlyVectorOptions],
) -> CurlyVectorPlotSet: ...


@overload
def curly_vector(
    ds: xr.Dataset,
    x: Hashable | None = None,
    y: Hashable | None = None,
    u: Hashable | None = None,
    v: Hashable | None = None,
    /,
    *,
    ax: Axes | None = None,
    isel: Any = None,
    **kwargs: Unpack[_CurlyVectorOptions],
) -> CurlyVectorPlotSet: ...


@overload
def curly_vector(
    *,
    ds: xr.Dataset,
    x: Hashable | None = None,
    y: Hashable | None = None,
    u: Hashable | None = None,
    v: Hashable | None = None,
    ax: Axes | None = None,
    isel: Any = None,
    **kwargs: Unpack[_CurlyVectorOptions],
) -> CurlyVectorPlotSet: ...


@overload
def curly_vector(
    *,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    ax: Axes | None = None,
    **kwargs: Unpack[_CurlyVectorOptions],
) -> CurlyVectorPlotSet: ...


@overload
def curly_vector(
    *,
    u: xr.DataArray,
    v: xr.DataArray,
    ax: Axes | None = None,
    **kwargs: Unpack[_CurlyVectorOptions],
) -> CurlyVectorPlotSet: ...


def curly_vector(
    *args: Any,
    ds: xr.Dataset | None = None,
    x: Any = None,
    y: Any = None,
    u: Any = None,
    v: Any = None,
    ax: Axes | None = None,
    density: Any = 1,
    linewidth: Any = None,
    linewidths: Any = None,
    color: Any = None,
    c: Any = None,
    cmap: Any = None,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    alpha: float | None = None,
    facecolor: Any = None,
    facecolors: Any = None,
    edgecolor: Any = None,
    edgecolors: Any = None,
    rasterized: bool | None = None,
    arrowsize: float = 1,
    arrowstyle: str = "->",
    transform: Any = None,
    zorder: float | None = None,
    start_points: Any = None,
    integration_direction: str = "both",
    grains: Any = 15,
    broken_streamlines: bool = True,
    anchor: str | None = None,
    pivot: str | None = None,
    ref_magnitude: float | None = None,
    ref_length: float | None = None,
    ref_length_px: float | None = None,
    min_frac_length: float = 0.0,
    min_distance: float | None = None,
    avoid_overlap: bool = False,
    min_path_distance: float | None = None,
    allow_non_uniform_grid: bool = False,
    ncl_preset: str | None = None,
    min_magnitude: float | None = None,
    max_magnitude: float | None = None,
    cyclic: bool = False,
    polar: bool = False,
    zero_field_label: str | bool | None = None,
    regrid_shape: Any = None,
    curvilinear_regrid_shape: Any = None,
    target_extent: Any = None,
    isel: Any = None,
    color_along_curve: bool = False,
) -> CurlyVectorPlotSet:
    """Plot NCL-like curly vectors from arrays or an xarray dataset.

    Parameters
    ----------
    ds : xarray.Dataset, optional
        Dataset source for the dataset-style call form. When ``ds`` is used as
        the first positional argument, ``x``, ``y``, ``u``, and ``v`` must be
        the corresponding coordinate and variable names inside that dataset.
    ax : matplotlib.axes.Axes, optional
        Target axes for the vector plot. If omitted,
        ``matplotlib.pyplot.gca()`` is used.
    x, y : array-like or hashable
        Coordinate definition for the vector field.

        For array-style calls, these may be 1D or 2D coordinate arrays. If 2D,
        they should describe a meshgrid-like layout matching the vector field.
        For dataset-style calls, they are the coordinate names inside ``ds``.
    u, v : array-like or hashable
        Vector components. For array-style calls, these are 2D numeric arrays
        aligned with the supplied coordinates. For dataset-style calls, they are
        variable names inside ``ds``.
    density : float or tuple of float, optional
        Controls the closeness of the rendered curly vectors. As in the
        low-level engine, ``density=1`` corresponds to the default NCL-like
        sampling density, and a tuple ``(density_x, density_y)`` can be used
        for anisotropic spacing.
    linewidth : float or 2D array, optional
        Width of the curved vector shafts. A field array must match the vector
        grid shape.
    linewidths : float or 2D array, optional
        Matplotlib ``quiver``-style alias for ``linewidth``.
    color : color-like or 2D array, optional
        Shaft color. If a 2D scalar field is supplied, Skyborn maps it through
        ``cmap`` and ``norm``.
    c : color-like or 2D array, optional
        Matplotlib-style alias for ``color``.
    cmap, norm
        Colormap and normalization controls used when ``color``/``c`` is a
        scalar field.
    vmin, vmax : float, optional
        Lower and upper normalization bounds used when ``color``/``c`` is a
        scalar field and ``norm`` is omitted.
    alpha : float, optional
        Matplotlib artist alpha applied to both the curved shafts and the
        arrow heads.
    facecolor, edgecolor : color-like, optional
        Explicit arrow-head fill and edge colors. When omitted, the resolved
        shaft color is reused.
    facecolors, edgecolors : color-like, optional
        Matplotlib-style aliases for ``facecolor`` and ``edgecolor``.
    rasterized : bool, optional
        Whether to rasterize the generated curly-vector artists when exporting
        to vector formats such as PDF or SVG.
    arrowsize : float, optional
        Scaling factor for the arrow size.
    arrowstyle : str, optional
        Supported arrow-head style. Use ``"->"`` for the open NCL-like line
        head (rendered as a continuous 3-vertex V-polyline with
        ``capstyle="butt"`` and ``joinstyle="round"`` so the apex closes
        cleanly) or ``"-|>"`` for a filled triangular head.
    transform : optional
        Coordinate transformation for the plot. Standard Matplotlib transforms
        are forwarded directly. Cartopy CRS-like objects are normalized
        internally.
    zorder : float, optional
        Z-order of the curved shafts and arrow heads.
    start_points : (N, 2) array-like, optional
        Explicit seed points for the curly-vector glyphs in data coordinates.
    integration_direction : {'forward', 'backward', 'both'}, optional
        Integrate the glyph shape in the forward, backward, or both directions.
    grains : int, optional
        Deprecated compatibility parameter. Non-default values emit a
        ``FutureWarning`` and do not alter NCL-like glyph geometry.
    broken_streamlines : bool, optional
        Deprecated compatibility parameter. ``False`` emits a
        ``FutureWarning`` and does not alter NCL-like glyph geometry.
    anchor : {'tail', 'center', 'head'} or None, optional
        Anchor point for the NCL-like curved-glyph renderer. If omitted, the
        anchor is inferred from ``integration_direction``.
    pivot : {'tail', 'mid', 'middle', 'tip'} or None, optional
        Matplotlib ``quiver``-style alias for ``anchor``.
    ref_magnitude : float, optional
        Reference magnitude used when mapping a physical vector magnitude to a
        display-space glyph length. If omitted, the maximum field magnitude is
        used.
    ref_length : float, optional
        Reference glyph length as a fraction of the axes width. If omitted, a
        NCL-like default scaled by ``arrowsize`` is used. Mutually exclusive
        with ``ref_length_px``.
    ref_length_px : float, optional
        Reference glyph length in absolute display pixels for cross-figure
        comparison. When specified, vectors with magnitude equal to
        ``ref_magnitude`` will be rendered with this exact pixel length,
        regardless of figure size or axes width. This enables consistent visual
        comparison of vector magnitudes across different plots, subplots, or
        figure sizes. Takes priority over ``ref_length`` if both are provided.
    min_frac_length : float, optional
        Minimum glyph length as a fraction of the reference length.
    min_distance : float, optional
        Minimum glyph-center spacing as a fraction of the axes width. If
        omitted, it is inferred from ``density``.
    avoid_overlap : bool, optional
        When ``True``, perform deterministic scan-order culling of colliding
        display-space curves whose paths come closer than the resolved
        clearance. Surviving glyphs are never shortened, preserving
        quantitative length agreement with :class:`CurlyVectorKey`. When
        ``min_path_distance`` is ``None``, clearance is derived from the
        resolved candidate spacing.
    min_path_distance : float, optional
        Explicit minimum path-to-path clearance in normalized viewport fraction
        (``>= 0.0``). Values ``> 0.0`` enable collision culling; ``0.0``
        disables it.
    ncl_preset : {None, 'profile'}, optional
        Optional preset override for NCL-like glyph tuning. In most cases you
        can leave this as ``None`` and let Skyborn choose the default behavior.
    min_magnitude : float, optional
        Minimum vector magnitude threshold for candidate glyph placement.
        Vectors below this threshold are excluded without mutating ``u``/``v``.
    max_magnitude : float, optional
        Maximum vector magnitude threshold for candidate glyph placement and
        automatic glyph length scaling.
    cyclic : bool, optional
        Whether to treat the x-axis as periodically wrapping (for global
        longitudinal grids such as ``0..357.5`` or ``0..360``).
    polar : bool, optional
        When ``True``, interpret ``(u, v)`` as ``(speed, angle_deg)`` in
        degrees counterclockwise from ``+x`` and convert to Cartesian components
        before plotting (masking negative speeds to ``NaN``).
    zero_field_label : str or bool, optional
        Centered axes annotation rendered when zero valid/in-range vectors are
        plotted. ``True`` renders ``"ZERO FIELD"``; a non-empty string renders
        that custom text.
    regrid_shape : int or (int, int), optional
        Target shape for projection-aware Cartopy regridding. This requires a
        Cartopy CRS-like ``transform`` and a GeoAxes with a projection.
    curvilinear_regrid_shape : int or (int, int), optional
        Target shape used when the source coordinates describe a curvilinear
        grid. If omitted, Skyborn infers a conservative default from the source
        grid and ``density``.
    target_extent : tuple of float, optional
        Explicit ``(xmin, xmax, ymin, ymax)`` target extent used during
        projection-aware regridding.
    isel : mapping or tuple, optional
        Dataset-only selection forwarded before extracting ``x``, ``y``, ``u``,
        and ``v`` from ``ds``.
    color_along_curve : bool, default: False
        When ``True`` and ``color``/``c`` is a 2D scalar field, sample the
        scalar field at every curve vertex and color each curved shaft segment
        continuously along the trajectory (with arrow heads colored by their
        tip vertex scalar). When ``False`` (default), each glyph uses a single
        color sampled at its anchor center.
    **kwargs
        Additional style and artist options supported by the public wrapper.

    Returns
    -------
    CurlyVectorPlotSet
        Container object with attributes

        - ``lines``: `.LineCollection` of the curved vector shafts (plus open
          ``"->"`` head V-polylines when ``arrowstyle="->"``).
        - ``arrows``: tuple of arrow-head artists added to the axes. Open
          ``"->"`` arrow styles append continuous 3-vertex V-polylines
          directly into ``lines`` (with ``capstyle="butt"`` and
          ``joinstyle="round"``) and therefore return an empty tuple.

    Notes
    -----
    Supported call styles

    - ``curly_vector(ax, x, y, u, v, ...)``
    - ``curly_vector(x, y, u, v, ..., ax=ax)``
    - ``curly_vector(x, y, u, v, ...)``
    - ``curly_vector(ax, u_da, v_da, ...)``
    - ``curly_vector(u_da, v_da, ..., ax=ax)``
    - ``curly_vector(u=u_da, v=v_da, ...)``
    - ``curly_vector(ds, u="u", v="v", ax=ax, ...)``
    - ``curly_vector(ds, x="lon", y="lat", u="u", v="v", ax=ax, ...)``
    """
    scope = locals()
    call_kwargs = {
        key: value
        for key, value in scope.items()
        if key != "args" and (key not in _CURLY_VECTOR_OMIT_WHEN_NONE or value is not None)
    }
    return _entry_adapter._dispatch_grid_plot(
        args,
        call_kwargs,
        api_name="curly_vector",
        from_arrays_fn=_curly_vector_from_arrays,
        from_dataset_fn=_curly_vector_from_dataset,
    )


@overload
def curly_vector_key(
    ax: Axes,
    curly_vector_set: CurlyVectorPlotSet,
    U: float = 2.0,
    units: str = "m/s",
    /,
    **kwargs: Unpack[_CurlyVectorKeyOptions],
) -> CurlyVectorKey: ...


@overload
def curly_vector_key(
    curly_vector_set: CurlyVectorPlotSet,
    U: float = 2.0,
    units: str = "m/s",
    /,
    *,
    ax: Axes | None = None,
    **kwargs: Unpack[_CurlyVectorKeyOptions],
) -> CurlyVectorKey: ...


@overload
def curly_vector_key(
    *,
    curly_vector_set: CurlyVectorPlotSet,
    ax: Axes | None = None,
    U: float = 2.0,
    units: str = "m/s",
    **kwargs: Unpack[_CurlyVectorKeyOptions],
) -> CurlyVectorKey: ...


def curly_vector_key(
    *args: Any,
    ax: Axes | None = None,
    curly_vector_set: CurlyVectorPlotSet | None = None,
    U: float = 2.0,
    units: str = "m/s",
    label: str | None = None,
    description: str | None = None,
    width: float = 0.15,
    height: float = 0.10,
    loc: Literal["lower left", "lower right", "upper left", "upper right"] = "lower right",
    x: float | None = None,
    y: float | None = None,
    coordinates: Literal["axes", "figure", "data", "inches"] = "axes",
    labelpos: Literal["N", "S", "E", "W"] = "N",
    labelsep: float | None = None,
    max_arrow_length: float = 0.08,
    color: Any = None,
    labelcolor: Any = None,
    fontproperties: Any = None,
    angle: float = 0.0,
    zorder: float | None = None,
    arrow_props: dict[str, Any] | None = None,
    patch_props: dict[str, Any] | None = None,
    text_props: dict[str, Any] | None = None,
    padding: float = 0.012,
    margin: float = 0.02,
    reference_speed: float = 2.0,
    center_label: bool | None = None,
    frameon: bool = True,
    show_description: bool = True,
    **kwargs: Any,
) -> CurlyVectorKey:
    """Add an NCL-like reference-vector annotation to axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        Target axes for the reference key. If omitted,
        ``matplotlib.pyplot.gca()`` is used.
    curly_vector_set : CurlyVectorPlotSet
        Plot result returned by :func:`curly_vector`. The key reads glyph scale
        and reference-length information from this object.
    U : float, optional
        Reference vector magnitude to display in the key. Defaults to ``2.0``.
    units : str, optional
        Units label displayed with the reference magnitude. Defaults to
        ``"m/s"``.
    label : str, optional
        Optional custom label text for the annotation.
    description : str, optional
        Optional secondary description line shown with the reference key.
    width, height : float, optional
        Minimum size of the reference-key box in axes coordinates.
    loc : {"lower left", "lower right", "upper left", "upper right"}, optional
        Preset box location used when explicit ``x``/``y`` coordinates are
        not provided.
    x, y : float, optional
        Explicit box anchor position in ``coordinates``. These two parameters
        must be provided together and override ``loc``.
    coordinates : {"axes", "figure", "data", "inches"}, optional
        Coordinate system used to interpret ``x`` and ``y`` (and ``loc`` when
        ``coordinates`` is ``"figure"`` or ``"inches"``). Defaults to
        ``"axes"``.
    labelpos : {"N", "S", "E", "W"}, optional
        Relative label placement around the reference arrow.
    labelsep : float, optional
        Distance in inches between the reference arrow and label text. When
        omitted, the NCL-style padding-derived spacing is used.
    max_arrow_length : float, optional
        Maximum arrow length used by the fallback reference-arrow geometry.
    color : color-like, optional
        Flat shortcut for the reference-arrow color. Explicit ``color`` inside
        ``arrow_props`` takes precedence.
    labelcolor : color-like, optional
        Flat shortcut for the label text color. Explicit ``color`` inside
        ``text_props`` takes precedence.
    fontproperties : dict or matplotlib.font_manager.FontProperties, optional
        Font properties for the key label text. Explicit keys inside
        ``text_props`` take precedence.
    angle : float, optional
        Rotation angle of the reference arrow in degrees anti-clockwise from
        the horizontal axis. Defaults to ``0.0``.
    zorder : float, optional
        Drawing order for the key artist. Defaults to ``10`` when omitted.
    arrow_props, patch_props, text_props : dict, optional
        Styling dictionaries forwarded to the low-level arrow, frame, and text
        artists.
    padding : float, optional
        Internal padding between the frame and the reference-arrow/text layout.
    margin : float, optional
        Margin from the axes or figure edge when ``loc`` is used.
    reference_speed : float, optional
        Fallback reference speed used when the plot set cannot provide a usable
        scale mapping.
    center_label : bool, optional
        Whether to center the main label rather than using the default
        north/south/east/west placement logic.
    frameon : bool, optional
        Whether to draw the surrounding reference-key frame.
    show_description : bool, optional
        Whether to render the description text when one is available.
    **kwargs
        Additional keyword arguments forwarded to :class:`CurlyVectorKey` and
        applied to the reference arrow artist (e.g. ``linewidth``, ``alpha``,
        ``linestyle``). Explicit keys inside ``arrow_props`` take precedence.

    Returns
    -------
    CurlyVectorKey
        The reference-key artist added to the axes.

    Notes
    -----
    Supported call styles

    - ``curly_vector_key(ax, curly_vector_set, U=2.0, ...)``
    - ``curly_vector_key(curly_vector_set, U=2.0, ax=ax, ...)``
    - ``curly_vector_key(curly_vector_set, ...)``
    """
    if not args and curly_vector_set is None:
        raise TypeError(
            "curly_vector_key() expects either (ax, curly_vector_set, ...) or (curly_vector_set, ...)"
        )

    remaining_args = list(args)
    if remaining_args and _looks_like_axes(remaining_args[0]):
        if ax is not None:
            raise TypeError("curly_vector_key() got multiple values for argument 'ax'")
        resolved_ax = remaining_args.pop(0)
    else:
        resolved_ax = ax if ax is not None else plt.gca()

    if remaining_args:
        resolved_set = remaining_args.pop(0)
    elif curly_vector_set is not None:
        resolved_set = curly_vector_set
    else:
        raise TypeError("curly_vector_key() missing required curly_vector_set argument")

    if remaining_args:
        resolved_U = float(remaining_args.pop(0))
    else:
        resolved_U = float(U)

    if remaining_args:
        resolved_units = str(remaining_args.pop(0))
    else:
        resolved_units = units

    if remaining_args:
        raise TypeError("curly_vector_key() received too many positional arguments")

    return CurlyVectorKey(
        ax=resolved_ax,
        curly_vector_set=resolved_set,
        U=resolved_U,
        units=resolved_units,
        label=label,
        description=description,
        width=width,
        height=height,
        loc=loc,
        x=x,
        y=y,
        coordinates=coordinates,
        labelpos=labelpos,
        labelsep=labelsep,
        max_arrow_length=max_arrow_length,
        color=color,
        labelcolor=labelcolor,
        fontproperties=fontproperties,
        angle=angle,
        zorder=zorder,
        arrow_props=arrow_props,
        patch_props=patch_props,
        text_props=text_props,
        padding=padding,
        margin=margin,
        reference_speed=reference_speed,
        center_label=center_label,
        frameon=frameon,
        show_description=show_description,
        **kwargs,
    )
