"""Unified NCL-style streamline API for Skyborn plots."""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Literal, TypedDict, overload

from ._adapters import curly_vector_entry as _entry_adapter
from ._core import streamline_engine as _streamline_engine
from ._core.result import StreamlinePlotSet

if TYPE_CHECKING:  # pragma: no cover
    import xarray as xr  # pragma: no cover
    from matplotlib.axes import Axes  # pragma: no cover
    from typing_extensions import Unpack  # pragma: no cover

    class _StreamlineOptions(TypedDict, total=False):
        density: Any
        linewidth: Any
        linewidths: Any
        hue: Hashable | None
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
        broken_streamlines: bool
        step_size: float | None
        min_line_spacing: float | None
        min_distance: float | None
        min_arrow_spacing: float | None
        arrow_length: float | None
        arrow_half_angle_rad: float
        line_start_stride: int | None
        arrow_stride: int
        min_step_factor: float
        length_check_count: int
        crossover_check_count: int
        interpolation: Literal["bessel", "linear"] | str
        map_direction: bool | None
        ncl_preset: str | None
        min_magnitude: float | None
        max_magnitude: float | None
        cyclic: bool
        polar: bool
        zero_field_label: str | bool | None
        color_along_curve: bool
        taper: bool
        style: str | None
        taper_linewidth: tuple[float, float] | None
        taper_alpha: tuple[float, float]
        comet_head: bool | None
        comet_head_size: float
        regrid_shape: Any
        curvilinear_regrid_shape: Any
        target_extent: Any


__all__ = [
    "StreamlinePlotSet",
    "streamline",
]

_STREAMLINE_IMPL_KWARG_NAMES = _streamline_engine._STREAMLINE_NCL_KWARG_NAMES
_STYLE_ALIAS_NAMES = (
    "hue",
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


_STREAMLINE_OMIT_WHEN_NONE = (
    "ds",
    "x",
    "y",
    "u",
    "v",
    "ax",
    "isel",
    "hue",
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


def _streamline_from_dataset(
    ds: xr.Dataset,
    x: Hashable | None = None,
    y: Hashable | None = None,
    u: Hashable | None = None,
    v: Hashable | None = None,
    ax: Axes | None = None,
    *,
    regrid_shape: Any = None,
    curvilinear_regrid_shape: Any = None,
    target_extent: Any = None,
    isel: Any = None,
    **kwargs: Any,
) -> StreamlinePlotSet:
    """Plot NCL-faithful streamlines from an xarray Dataset."""
    style_aliases = {name: kwargs.get(name) for name in _STYLE_ALIAS_NAMES}
    forward_kwargs = {name: kwargs[name] for name in _STREAMLINE_IMPL_KWARG_NAMES if name in kwargs}
    return _entry_adapter._dispatch_plot_from_dataset(
        ds,
        x,
        y,
        u,
        v,
        ax=ax,
        style_aliases=style_aliases,
        forward_kwargs=forward_kwargs,
        target_fn=_streamline_engine._streamline_ncl_impl,
        regrid_shape=regrid_shape,
        curvilinear_regrid_shape=curvilinear_regrid_shape,
        target_extent=target_extent,
        isel=isel,
        pass_regridded=True,
        func_name="streamline",
    )


def _streamline_from_arrays(
    ax: Axes,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    *,
    regrid_shape: Any = None,
    curvilinear_regrid_shape: Any = None,
    target_extent: Any = None,
    **kwargs: Any,
) -> StreamlinePlotSet:
    """Array-input adapter preserving irregular 1D, Cartopy, and curvilinear support."""
    style_aliases = {name: kwargs.get(name) for name in _STYLE_ALIAS_NAMES}
    forward_kwargs = {name: kwargs[name] for name in _STREAMLINE_IMPL_KWARG_NAMES if name in kwargs}
    return _entry_adapter._dispatch_plot_from_arrays(
        ax,
        x,
        y,
        u,
        v,
        style_aliases=style_aliases,
        forward_kwargs=forward_kwargs,
        target_fn=_streamline_engine._streamline_ncl_impl,
        regrid_shape=regrid_shape,
        curvilinear_regrid_shape=curvilinear_regrid_shape,
        target_extent=target_extent,
        pass_regridded=True,
        func_name="streamline",
    )


@overload
def streamline(
    ax: Axes,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    /,
    **kwargs: Unpack[_StreamlineOptions],
) -> StreamlinePlotSet: ...


@overload
def streamline(
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    /,
    *,
    ax: Axes | None = None,
    **kwargs: Unpack[_StreamlineOptions],
) -> StreamlinePlotSet: ...


@overload
def streamline(
    ax: Axes,
    u: xr.DataArray,
    v: xr.DataArray,
    /,
    **kwargs: Unpack[_StreamlineOptions],
) -> StreamlinePlotSet: ...


@overload
def streamline(
    u: xr.DataArray,
    v: xr.DataArray,
    /,
    *,
    ax: Axes | None = None,
    **kwargs: Unpack[_StreamlineOptions],
) -> StreamlinePlotSet: ...


@overload
def streamline(
    ds: xr.Dataset,
    x: Hashable | None = None,
    y: Hashable | None = None,
    u: Hashable | None = None,
    v: Hashable | None = None,
    /,
    *,
    ax: Axes | None = None,
    isel: Any = None,
    **kwargs: Unpack[_StreamlineOptions],
) -> StreamlinePlotSet: ...


@overload
def streamline(
    *,
    ds: xr.Dataset,
    x: Hashable | None = None,
    y: Hashable | None = None,
    u: Hashable | None = None,
    v: Hashable | None = None,
    ax: Axes | None = None,
    isel: Any = None,
    **kwargs: Unpack[_StreamlineOptions],
) -> StreamlinePlotSet: ...


@overload
def streamline(
    *,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    ax: Axes | None = None,
    **kwargs: Unpack[_StreamlineOptions],
) -> StreamlinePlotSet: ...


@overload
def streamline(
    *,
    u: xr.DataArray,
    v: xr.DataArray,
    ax: Axes | None = None,
    **kwargs: Unpack[_StreamlineOptions],
) -> StreamlinePlotSet: ...


def streamline(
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
    hue: Hashable | None = None,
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
    regrid_shape: Any = None,
    curvilinear_regrid_shape: Any = None,
    target_extent: Any = None,
    isel: Any = None,
) -> StreamlinePlotSet:
    """Plot NCL-faithful streamlines from arrays or an xarray Dataset.

    Supports native non-uniform 1D coordinates (such as pressure or sigma
    levels without uniform resampling), Bessel/linear interpolation,
    Cartopy projections with cyclic longitude wrapping, and dynamic
    display-space recomputation when axes scales, limits, or sizes change.

    Parameters
    ----------
    ds : xarray.Dataset, optional
        Dataset source for dataset-style calls.
    ax : matplotlib.axes.Axes, optional
        Target axes. Defaults to ``matplotlib.pyplot.gca()`` when omitted.
    x, y : array-like or hashable
        1D or 2D grid coordinates (or coordinate names inside ``ds``).
        Non-uniform 1D axes (including descending axes) are handled natively
        without resampling to a uniform grid.
    u, v : array-like or hashable
        2D vector components (or variable names inside ``ds``).
    density : float or tuple of float, default: 1
        Controls streamline spacing when ``min_line_spacing`` is ``None``.
    linewidth, linewidths : float, 2D array, or hashable, optional
        Streamline width (or 2D field matching the grid, or a variable name in
        ``ds`` on Dataset calls).
    hue : hashable, optional
        Dataset-only variable name in ``ds`` used to color streamlines through
        ``cmap`` and ``norm``. Cannot be combined with ``color`` or ``c``.
    color, c : color-like, ``"magnitude"``, 2D array, or hashable, optional
        Streamline color. Pass ``"magnitude"``, a 2D scalar array, or a
        non-color Dataset variable name (on Dataset calls) to map values
        through ``cmap`` and ``norm``.
    cmap, norm : optional
        Colormap and normalization used when coloring by a scalar field.
    vmin, vmax : float, optional
        Scalar normalization bounds when ``norm`` is omitted.
    alpha : float, optional
        Artist alpha in ``[0, 1]``.
    facecolor, facecolors, edgecolor, edgecolors : color-like, optional
        Fill and edge colors for filled arrowheads (``"-|>"`` and ``"swept"``).
    rasterized : bool, optional
        Whether to rasterize the streamline artists.
    arrowsize : float, default: 1.0
        Scaling multiplier for arrowhead length.
    arrowstyle : {"->", "-|>", "swept"}, default: "->"
        Arrowhead geometry style. ``"->"`` draws open 3-vertex arrowheads inside
        ``lines``; ``"-|>"`` and ``"swept"`` draw filled polygon arrowheads in
        ``arrows``.
    transform : optional
        Matplotlib transform or Cartopy CRS.
    zorder : float, optional
        Drawing z-order.
    start_points : (N, 2) array-like, optional
        Explicit seed coordinates in data space.
    integration_direction : {"both", "forward", "backward"}, default: "both"
        Direction to integrate from each seed.
    broken_streamlines : bool, default: True
        When ``False``, disables proximity crossover termination (enforces
        ``crossover_check_count=0``), even if ``min_line_spacing`` is also
        provided.
    step_size : float, optional
        Integration step size as a fraction of axes width. When ``None``,
        uses NCL's resolution-independent dynamic step size.
    min_line_spacing : float, optional
        Minimum line-to-line spacing as a fraction of axes width. When
        ``None``, uses NCL's resolution-independent dynamic line spacing scaled
        by ``density``.
    min_distance : float, optional
        Minimum seed spacing as a fraction of axes width (activates spatial-hash
        seed thinning when ``> 0``; ``None`` uses ``line_start_stride``).
    min_arrow_spacing : float, optional
        Minimum arc-length spacing between arrowheads along a streamline as a
        fraction of axes width.
    arrow_length : float, optional
        Base arrowhead length as a fraction of axes width. When ``None``, uses
        NCL's resolution-independent dynamic arrowhead size scaled by
        ``arrowsize`` with ``stutil.f`` linewidth compensation.
    arrow_half_angle_rad : float, default: 0.5
        Half-angle of arrowhead barbs in radians.
    line_start_stride : int, optional
        Grid-cell stride for candidate seeding when ``min_distance`` is
        ``None``. When ``None``, adapts automatically to the grid-to-viewport
        spacing ratio.
    arrow_stride : int, default: 2
        Grid-cell transition stride for arrowhead placement when
        ``min_arrow_spacing`` is ``None``.
    min_step_factor : float, default: 2.0
        Stagnation displacement factor checked every ``length_check_count`` steps.
    length_check_count : int, default: 35
        Step interval for stagnation progress checks.
    crossover_check_count : int, default: -99
        NCL crossover check cadence (``< 0`` checks on new box entry; ``0``
        disables; ``> 0`` checks on box entry and every N steps).
    interpolation : {"bessel", "linear"}, default: "bessel"
        2D interpolation method (16-point Bessel with bilinear fallback, or
        bilinear).
    map_direction : bool, optional
        If ``True``, map physical ``(u, v)`` through the local display Jacobian.
        Defaults to ``False`` when ``ncl_preset="profile"``, else ``True``.
    ncl_preset : {None, "profile"}, optional
        Preset for vertical ``(lat, pressure)`` cross-sections (defaults
        ``map_direction=False``).
    min_magnitude, max_magnitude : float, optional
        Vector magnitude thresholds for tracing.
    cyclic : bool, default: False
        Enable periodic wrapping along ``x`` (e.g., global longitudes).
    polar : bool, default: False
        Interpret ``(u, v)`` as ``(speed, angle_deg)``.
    zero_field_label : str or bool, optional
        Centered axes annotation when zero valid vectors are plotted.
    color_along_curve : bool, default: True
        When ``True`` and ``color`` is a scalar field (or ``"magnitude"``),
        color each segment continuously along the streamline trajectory.
    taper : bool, default: False
        When ``True``, ramp linewidth and opacity along each streamline from a
        faint tail to a bright leading head (comet-tail style).
    style : {None, "ncl", "comet"}, optional
        Pass ``"comet"`` to enable tapered comet-tail streamlines with bright
        leading head markers and no mid-curve arrowheads.
    taper_linewidth : tuple[float, float], optional
        ``(tail_lw, head_lw)`` when ``taper=True`` or ``style="comet"``.
        Defaults to ``(0.25 * linewidth, 1.8 * linewidth)``.
    taper_alpha : tuple[float, float], default: (0.08, 0.95)
        ``(tail_alpha, head_alpha)`` opacity ramp along each tapered curve.
    comet_head : bool, optional
        Whether to draw circular leading head dots on tapered streamlines.
        Defaults to ``True`` when tapered, ``False`` otherwise.
    comet_head_size : float, default: 2.2
        Radius multiplier for leading comet head markers.
    regrid_shape, curvilinear_regrid_shape, target_extent : optional
        Regridding controls for Cartopy projections or curvilinear grids.
    isel : mapping or tuple, optional
        Dataset-only index selection forwarded before extracting variables.

    Returns
    -------
    StreamlinePlotSet
        Container with ``.lines``, ``.arrows``, ``.zero_field_text``, and
        ``.remove()``.

    Notes
    -----
    Supported call styles

    - ``streamline(ax, x, y, u, v, ...)``
    - ``streamline(x, y, u, v, ..., ax=ax)``
    - ``streamline(x, y, u, v, ...)``
    - ``streamline(ax, u_da, v_da, ...)``
    - ``streamline(u_da, v_da, ..., ax=ax)``
    - ``streamline(u=u_da, v=v_da, ...)``
    - ``streamline(ds, u="u", v="v", ax=ax, ...)``
    - ``streamline(ds, x="lon", y="lat", u="u", v="v", ax=ax, ...)``
    """
    scope = locals()
    call_kwargs = {
        key: value
        for key, value in scope.items()
        if key != "args" and (key not in _STREAMLINE_OMIT_WHEN_NONE or value is not None)
    }
    return _entry_adapter._dispatch_grid_plot(
        args,
        call_kwargs,
        api_name="streamline",
        from_arrays_fn=_streamline_from_arrays,
        from_dataset_fn=_streamline_from_dataset,
    )
